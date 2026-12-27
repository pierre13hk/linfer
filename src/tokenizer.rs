//! Byte-level BPE tokenizer (GPT-2 style), as used by SmolLM2.
//!
//! Encoding pipeline:
//!   text
//!   -> pre-tokenize: split into pieces (each digit alone, then the GPT-2 regex)
//!   -> byte-level: map each piece's UTF-8 bytes to printable chars (b' ' -> 'Ġ')
//!   -> BPE: merge adjacent symbols, lowest merge rank first, until none apply
//!   -> look up each final symbol in the vocab
//!
//! Decoding is the reverse: ids -> symbols -> chars -> bytes -> UTF-8.

use std::collections::HashMap;
use std::path::Path;

use anyhow::Context;
use fancy_regex::Regex;

use crate::error::Result;

/// The GPT-2 pre-tokenization pattern. `\s+(?!\S)` needs lookahead, hence fancy-regex.
const GPT2_PATTERN: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

pub struct Tokenizer {
    /// Symbol (in byte-level char space, e.g. "Ġthe") -> token id.
    vocab: HashMap<String, u32>,
    /// Token id -> symbol. Inverse of `vocab`.
    id_to_token: Vec<String>,
    /// Pair of adjacent symbols -> merge rank. Lower rank = merged first.
    merges: HashMap<(String, String), usize>,
    pattern: Regex,
}

impl Tokenizer {
    /// Loads `vocab.json` and `merges.txt` from a model directory.
    pub fn from_dir(dir: &Path) -> Result<Self> {
        let vocab_path = dir.join("vocab.json");
        let vocab: HashMap<String, u32> = serde_json::from_slice(
            &std::fs::read(&vocab_path)
                .with_context(|| format!("reading {}", vocab_path.display()))?,
        )?;

        let mut id_to_token = vec![String::new(); vocab.len()];
        for (token, &id) in &vocab {
            id_to_token[id as usize] = token.clone();
        }

        let merges_path = dir.join("merges.txt");
        let merges = std::fs::read_to_string(&merges_path)
            .with_context(|| format!("reading {}", merges_path.display()))?
            .lines()
            .filter(|line| !line.starts_with("#version"))
            .enumerate()
            .map(|(rank, line)| {
                let (a, b) = line
                    .split_once(' ')
                    .with_context(|| format!("malformed merge line {line:?}"))?;
                Ok(((a.to_owned(), b.to_owned()), rank))
            })
            .collect::<Result<_>>()?;

        Ok(Self {
            vocab,
            id_to_token,
            merges,
            pattern: Regex::new(GPT2_PATTERN)?,
        })
    }

    #[allow(dead_code)]
    pub fn vocab_size(&self) -> usize {
        self.vocab.len()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        // TODO: pre_tokenize, then for each piece: byte-level map -> bpe -> vocab lookup.
        let blvlm = bytes_to_unicode();
        let pre = self.pre_tokenize(text);
        let mut byte_lvl_mapped = Vec::<String>::new();
        for i in 0..pre.len() {
            let mut s = String::new();
            let piece: &String = pre.get(i).unwrap();
            for b in piece.bytes() {
                s.push(blvlm[b as usize]);
            }
            let mut bpe = self.bpe(&s);
            byte_lvl_mapped.append(&mut bpe);
        }
        let res: Vec<u32> = byte_lvl_mapped.iter().map(|e| self.vocab[e]).collect();
        res
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        // TODO: ids -> symbols -> chars -> bytes (inverse of bytes_to_unicode) -> UTF-8.
        let b2u = bytes_to_unicode();
        let mut b2u_reversed = HashMap::<char, u8>::new();
        for (i, ch) in b2u.iter().enumerate() {
            b2u_reversed.insert(*ch, i as u8);
        }
        let mut res = Vec::<u8>::new();
        for i in ids {
            let symbol = self
                .id_to_token
                .get(*i as usize)
                .expect("token id out of vocab range");
            for c in symbol.chars() {
                let utf8 = b2u_reversed
                    .get(&c)
                    .expect("failed to find char in bytes_to_unicode in decode");
                res.push(*utf8);
            }
        }
        String::from_utf8_lossy(&res).into_owned()
    }

    /// Splits text into pieces that BPE never merges across.
    ///
    /// SmolLM2 runs two pre-tokenizers in sequence:
    /// 1. `Digits { individual_digits: true }`: every digit becomes its own piece.
    /// 2. `ByteLevel { use_regex: true }`: `self.pattern` splits the remaining pieces.
    fn pre_tokenize(&self, text: &str) -> Vec<String> {
        let mut res = Vec::<String>::new();
        let mut curr = String::new();
        for c in text.chars() {
            if c.is_numeric() {
                if !curr.is_empty() {
                    res.push(curr.clone());
                }
                res.push(c.to_string());
                curr.clear();
                continue;
            }
            curr.push(c);
        }
        if !curr.is_empty() {
            res.push(curr.clone());
        }

        let mut fin = Vec::<String>::new();
        for s in res {
            let items: Vec<_> = self.pattern.find_iter(&s).map(|m| m.unwrap()).collect();
            for i in items {
                fin.push(String::from(i.as_str()));
            }
        }
        fin
    }

    /// Runs BPE on one pre-tokenized piece (already in byte-level char space).
    ///
    /// Start with one symbol per char, then repeatedly merge the adjacent pair
    /// with the lowest rank in `self.merges` until no pair is mergeable.
    fn bpe(&self, piece: &str) -> Vec<String> {
        let mut symbols: Vec<String> = piece.chars().map(String::from).collect();

        loop {
            // Find the adjacent pair with the lowest merge rank (ties -> leftmost).
            let best = symbols
                .windows(2)
                .enumerate()
                .filter_map(|(i, pair)| {
                    let key = (pair[0].clone(), pair[1].clone());
                    self.merges.get(&key).map(|&rank| (rank, i))
                })
                .min();

            let Some((_, i)) = best else { break };

            // Fuse symbols[i] and symbols[i + 1] into one.
            let right = symbols.remove(i + 1);
            symbols[i].push_str(&right);
        }

        symbols
    }
}

/// GPT-2's byte -> char table, so every byte maps to a printable, non-whitespace char.
///
/// Printable bytes (`!`..=`~`, `¡`..=`¬`, `®`..=`ÿ`) map to themselves; the other
/// 68 bytes map to chars starting at U+0100, in byte order. Hence b' ' -> 'Ġ' (U+0120).
fn bytes_to_unicode() -> [char; 256] {
    // '\0' marks "not assigned yet"; byte 0 is never printable so it can't collide.
    let mut table = ['\0'; 256];

    for b in (b'!'..=b'~').chain(0xA1..=0xAC).chain(0xAE..=0xFF) {
        table[b as usize] = b as char;
    }

    let mut n = 0;
    for slot in table.iter_mut().filter(|c| **c == '\0') {
        *slot = char::from_u32(256 + n).unwrap();
        n += 1;
    }
    table
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{MODEL, download_model};

    const SAMPLES: &[&str] = &[
        "Hello, world!",
        "The quick brown fox jumps over the lazy dog.",
        "  leading and trailing spaces  ",
        "tabs\tand\nnewlines\n\n",
        "numbers: 3.14159 and 2026-10-28",
        "contractions: I'm, you're, they'll, it's",
        "Café, naïve, garçon, à bientôt",
        "emoji 🦀🚀 and CJK 你好世界",
        "fn main() { println!(\"{}\", x + 1); }",
        "",
        " ",
        "\n",
        "a",
        "7",
        "a  b   c",
        "   \n  x",
        "trailing whitespace  \n",
        "abc123def",
        "1,000,000.50",
        "SHOUTING: I'LL DO IT, DON'T",
        "😀",
        "ZWJ family 👨‍👩‍👧",
        "\u{0}control\u{7f}bytes",
    ];

    /// Multi-byte chars whose tokens can split mid-character.
    const MULTIBYTE: &[&str] = &["😀🦀", "你好世界", "naïve café", "👨‍👩‍👧"];

    async fn tokenizers() -> (Tokenizer, tokenizers::Tokenizer) {
        let dir = download_model(MODEL).await.unwrap();
        let ours = Tokenizer::from_dir(&dir).unwrap();
        let reference = tokenizers::Tokenizer::from_file(dir.join("tokenizer.json")).unwrap();
        (ours, reference)
    }

    /// The reference's pre-tokenizer output, as slices of the original text.
    ///
    /// Its own split strings are already byte-level mapped (" world" -> "Ġworld"),
    /// so we slice `text` with the split offsets instead.
    fn reference_pieces<'a>(reference: &tokenizers::Tokenizer, text: &'a str) -> Vec<&'a str> {
        use tokenizers::{OffsetReferential, OffsetType, PreTokenizedString, PreTokenizer};

        let mut pretokenized = PreTokenizedString::from(text);
        reference
            .get_pre_tokenizer()
            .unwrap()
            .pre_tokenize(&mut pretokenized)
            .unwrap();
        pretokenized
            .get_splits(OffsetReferential::Original, OffsetType::Byte)
            .into_iter()
            .map(|(_, (start, end), _)| &text[start..end])
            .collect()
    }

    #[tokio::test]
    async fn pre_tokenize_examples() {
        let (ours, _) = tokenizers().await;
        let cases: &[(&str, &[&str])] = &[
            ("Hello world", &["Hello", " world"]),
            ("I'm here!", &["I", "'m", " here", "!"]),
            ("2026", &["2", "0", "2", "6"]),
            ("abc 123", &["abc", " ", "1", "2", "3"]),
            ("a  b", &["a", " ", " b"]),
            ("x\n\ny", &["x", "\n", "\n", "y"]),
            ("", &[]),
        ];
        for (text, expected) in cases {
            assert_eq!(ours.pre_tokenize(text), *expected, "text: {text:?}");
        }
    }

    #[tokio::test]
    async fn pre_tokenize_matches_reference() {
        let (ours, reference) = tokenizers().await;
        for text in SAMPLES {
            assert_eq!(
                ours.pre_tokenize(text),
                reference_pieces(&reference, text),
                "text: {text:?}"
            );
        }
    }

    #[test]
    fn bytes_to_unicode_is_a_bijection() {
        let table = bytes_to_unicode();
        let unique: std::collections::HashSet<_> = table.iter().collect();
        assert_eq!(unique.len(), 256);
        assert_eq!(table[b'a' as usize], 'a');
        assert_eq!(table[b' ' as usize], 'Ġ');
        assert_eq!(table[b'\n' as usize], 'Ċ');
    }

    #[tokio::test]
    async fn encode_matches_reference() {
        let (ours, reference) = tokenizers().await;
        for text in SAMPLES {
            let expected = reference.encode(*text, false).unwrap().get_ids().to_vec();
            assert_eq!(ours.encode(text), expected, "text: {text:?}");
        }
    }

    #[tokio::test]
    async fn decode_matches_reference() {
        let (ours, reference) = tokenizers().await;
        for text in SAMPLES {
            let ids = reference.encode(*text, false).unwrap().get_ids().to_vec();
            assert_eq!(
                ours.decode(&ids),
                reference.decode(&ids, false).unwrap(),
                "text: {text:?}"
            );
        }
    }

    #[tokio::test]
    async fn decode_inverts_encode() {
        let (ours, _) = tokenizers().await;
        for text in SAMPLES.iter().chain(MULTIBYTE) {
            assert_eq!(ours.decode(&ours.encode(text)), *text, "text: {text:?}");
        }
    }

    #[tokio::test]
    async fn decode_of_no_ids_is_empty() {
        let (ours, _) = tokenizers().await;
        assert_eq!(ours.decode(&[]), "");
    }

    /// Every prefix of the ids, as during streaming generation: a prefix can end
    /// mid-character, which must be replaced with U+FFFD rather than panic.
    #[tokio::test]
    async fn decode_of_partial_character_matches_reference() {
        let (ours, reference) = tokenizers().await;
        for text in MULTIBYTE {
            let ids = reference.encode(*text, false).unwrap().get_ids().to_vec();
            for end in 0..=ids.len() {
                let prefix = &ids[..end];
                assert_eq!(
                    ours.decode(prefix),
                    reference.decode(prefix, false).unwrap(),
                    "text: {text:?}, ids: {prefix:?}"
                );
            }
        }
    }
}
