//! The GPT-2 byte alphabet: one printable character for each of the 256 bytes.

use std::sync::LazyLock;

static ALPHABET: LazyLock<[char; 256]> = LazyLock::new(|| {
    let mut next = 0x100;
    std::array::from_fn(|byte| {
        let byte = byte as u8;
        if matches!(byte, 0x21..=0x7E | 0xA1..=0xAC | 0xAE..=0xFF) {
            char::from(byte)
        } else {
            let ch = char::from_u32(next).expect("U+0100..=U+0143 are characters");
            next += 1;
            ch
        }
    })
});

/// The printable character of each byte, indexed by byte.
pub fn byte_level_alphabet() -> &'static [char; 256] {
    &ALPHABET
}

/// `text` as a byte-level vocabulary spells it.
pub fn byte_level_spelling(text: &str) -> String {
    text.bytes()
        .map(|byte| ALPHABET[usize::from(byte)])
        .collect()
}

/// The byte that `ch` stands for, or `None` outside the alphabet.
pub fn byte_level_byte(ch: char) -> Option<u8> {
    match ch {
        '\u{21}'..='\u{7E}' | '\u{A1}'..='\u{AC}' | '\u{AE}'..='\u{FF}' => Some(ch as u8),
        '\u{100}'..='\u{143}' => ALPHABET.iter().position(|&c| c == ch).map(|b| b as u8),
        _ => None,
    }
}
