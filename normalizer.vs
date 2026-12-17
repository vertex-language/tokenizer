/// Text normalizers matching Hugging Face and SentencePiece pipelines.
package tokenizer

import { Regex } from "regex"

@derive(Clone)
internal enum Normalizer {
    None
    Sequence(Vec<Normalizer>)
    Prepend { prepend: string }
    ReplaceLiteral { pattern: string; content: string }
    ReplaceRegex { regex: Regex; content: string }
    Strip { left: bool; right: bool }
    Lowercase
    StripAccents
    Nfc
    Nfkc
    Nfd
    Nfkd
    Nmt
    Bert {
        cleanText: bool
        handleChineseChars: bool
        stripAccents: bool
        lowercase: bool
    }
    ByteLevel
}

implement Normalizer {
    internal func normalize(&self, text: &string) -> string {
        match self {
            Normalizer.None | Normalizer.ByteLevel => String.from(text)
            Normalizer.Sequence(steps) => {
                var cur = String.from(text)
                var i: uint = 0
                while i < steps.len() {
                    cur = steps[i].normalize(cur.asStr())
                    i += 1
                }
                cur
            }
            Normalizer.Prepend { prepend } => {
                if text.isEmpty() {
                    return String.new()
                }
                var out = String.withCapacity(prepend.len() + text.len())
                out.pushStr(prepend.asStr())
                out.pushStr(text)
                out
            }
            Normalizer.ReplaceLiteral { pattern, content } => {
                if pattern.isEmpty() {
                    return String.from(text)
                }
                replaceLiteralAll(text, pattern.asStr(), content.asStr())
            }
            Normalizer.ReplaceRegex { regex, content } => {
                let replaced = regex.replaceAll(text, content.asStr())
                String.from(&*replaced)
            }
            Normalizer.Strip { left, right } => {
                stripWhitespace(text, *left, *right)
            }
            Normalizer.Lowercase => toLowercase(text)
            Normalizer.StripAccents => stripAccents(text)
            Normalizer.Nfc => normalizeNfc(text)
            Normalizer.Nfkc => normalizeNfkc(text)
            Normalizer.Nfd => normalizeNfd(text)
            Normalizer.Nfkd => normalizeNfkd(text)
            Normalizer.Nmt => normalizeNmt(text)
            Normalizer.Bert { cleanText, handleChineseChars, stripAccents: doStrip, lowercase } => {
                normalizeBert(text, *cleanText, *handleChineseChars, *doStrip, *lowercase)
            }
        }
    }
}

internal func replaceLiteralAll(text: &string, needle: &string, replacement: &string) -> string {
    if needle.isEmpty() || text.len() < needle.len() {
        return String.from(text)
    }
    let hay = text.asBytes()
    let pat = needle.asBytes()
    var out = String.withCapacity(text.len())
    var i: uint = 0
    while i < hay.len() {
        if i + pat.len() <= hay.len() && bytesEq(&hay[i..i + pat.len()], pat) {
            out.pushStr(replacement)
            i += pat.len()
        } else {
            let next = nextCharBoundary(text, i)
            out.pushStr(&text[i..next])
            i = next
        }
    }
    out
}

internal func bytesEq(a: &[uint8], b: &[uint8]) -> bool {
    if a.len() != b.len() { return false }
    var i: uint = 0
    while i < a.len() {
        if a[i] != b[i] { return false }
        i += 1
    }
    true
}

func stripWhitespace(text: &string, left: bool, right: bool) -> string {
    var start: uint = 0
    var end = text.len()
    if left {
        while start < end && isSpaceAt(text, start) {
            start = nextCharBoundary(text, start)
        }
    }
    if right {
        while end > start && isAsciiOrSpaceBefore(text, end) {
            end = prevCharBoundary(text, end)
        }
    }
    String.from(&text[start..end])
}

/// SentencePiece NMT normalizer: strips control chars and maps odd whitespace to ASCII space.
func normalizeNmt(text: &string) -> string {
    var out = String.withCapacity(text.len())
    for ch in text.chars() {
        let cp = ch as uint32
        if (cp >= 0x0001 && cp <= 0x0008)
            || cp == 0x000B
            || (cp >= 0x000E && cp <= 0x001F)
            || cp == 0x007F
            || cp == 0x008F
            || cp == 0x009F
            || cp == 0xFEFF
        {
            continue
        }
        if cp == 0x0009 || cp == 0x000A || cp == 0x000C || cp == 0x000D || cp == 0x1680
            || (cp >= 0x200B && cp <= 0x200F)
            || cp == 0x2028 || cp == 0x2029 || cp == 0x2581
            || cp == 0xFEFF || cp == 0xFFFD
        {
            if cp == 0x2581 || cp == 0xFFFD {
                out.push(ch)
            } else {
                out.push(' ')
            }
        } else {
            out.push(ch)
        }
    }
    out
}

func isBertControl(cp: uint32) -> bool {
    if cp == 0x09 || cp == 0x0A || cp == 0x0D {
        return false
    }
    (cp < 0x20) || (cp >= 0x7F && cp <= 0x9F) || cp == 0xFEFF
}

func isCjkChar(cp: uint32) -> bool {
    (cp >= 0x4E00 && cp <= 0x9FFF)
        || (cp >= 0x3400 && cp <= 0x4DBF)
        || (cp >= 0x20000 && cp <= 0x2A6DF)
        || (cp >= 0x2A700 && cp <= 0x2B73F)
        || (cp >= 0x2B740 && cp <= 0x2B81F)
        || (cp >= 0x2B820 && cp <= 0x2CEAF)
        || (cp >= 0xF900 && cp <= 0xFAFF)
        || (cp >= 0x2F800 && cp <= 0x2FA1F)
}

func normalizeBert(
    text: &string,
    cleanText: bool,
    handleChineseChars: bool,
    doStripAccents: bool,
    lowercase: bool,
) -> string {
    var out = String.withCapacity(text.len())
    for ch in text.chars() {
        let cp = ch as uint32
        if cleanText {
            if cp == 0 || cp == 0xFFFD || isBertControl(cp) {
                continue
            }
            if isUnicodeWhitespace(cp) {
                out.push(' ')
                continue
            }
        }
        if handleChineseChars && isCjkChar(cp) {
            out.push(' ')
            out.push(ch)
            out.push(' ')
            continue
        }
        out.push(ch)
    }
    if lowercase {
        out = toLowercase(out.asStr())
    }
    if doStripAccents {
        out = stripAccents(out.asStr())
    }
    out
}
