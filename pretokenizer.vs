/// Pre-tokenizers, GPT-2 byte-level Unicode mapping, and PCRE possessive regex normalization.
package tokenizer

import { Regex } from "regex"

@derive(Clone, Copy, PartialEq, Eq, Debug)
internal enum SplitBehavior {
    Removed
    Isolated
    MergedWithPrevious
    MergedWithNext
    Contiguous
}

@derive(Clone, Copy, PartialEq, Eq, Debug)
internal enum PrependScheme {
    Always
    First
    Never
}

@derive(Clone, Debug)
internal struct PreToken {
    text: string
    start: uint
    end: uint
}

@derive(Clone)
internal enum PreTokenizer {
    None
    Sequence(Vec<PreTokenizer>)
    SplitRegex { regex: Regex; behavior: SplitBehavior; invert: bool }
    SplitLiteral { pattern: string; behavior: SplitBehavior; invert: bool }
    ByteLevel { addPrefixSpace: bool; trimOffsets: bool; useRegex: bool; regex: Option<Regex> }
    Metaspace { replacement: char; prependScheme: PrependScheme; split: bool }
    Digits { individualDigits: bool }
    Punctuation { behavior: SplitBehavior }
    Whitespace { regex: Regex }
    WhitespaceSplit
    Bert
}

/// Canonical GPT-2 byte-level pre-tokenizer regex.
internal const GPT2_REGEX: &static string =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"

/// Canonical Llama 3 / cl100k_base pre-tokenizer regex.
internal const LLAMA3_REGEX: &static string =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

/// Canonical Qwen 2 / Qwen 2.5 / Qwen 3 pre-tokenizer regex (single digits).
internal const QWEN2_REGEX: &static string =
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"

/// Canonical OpenAI o200k_base / GPT-4o / gpt-oss pre-tokenizer regex.
internal const O200K_REGEX: &static string =
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"

/// Canonical Mistral Tekken pre-tokenizer regex.
internal const TEKKEN_REGEX: &static string =
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"

/// Canonical DeepSeek LLM / V2 / V3 pre-tokenizer regex.
internal const DEEPSEEK_REGEX: &static string =
    r"[\r\n]|[\p{N}]{1}|[\p{L}]+|[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"

/// Converts PCRE possessive quantifiers (`?+`, `++`, `*+`) outside `[...]`
/// character classes into standard greedy quantifiers (`?`, `+`, `*`) for
/// linear-time `vertex-language/regex` compilation.
internal func normalizePreTokenizerRegex(pattern: &string) -> string {
    let b = pattern.asBytes()
    var out = String.withCapacity(b.len())
    var i: uint = 0
    var inClass = false
    var escaped = false

    while i < b.len() {
        let c = b[i]
        if escaped {
            out.push(c as char)
            escaped = false
            i += 1
            continue
        }
        if c == b'\\' {
            out.push('\\')
            escaped = true
            i += 1
            continue
        }
        if inClass {
            if c == b']' {
                inClass = false
            }
            let next = nextCharBoundary(pattern, i)
            out.pushStr(&pattern[i..next])
            i = next
            continue
        }
        if c == b'[' {
            inClass = true
            out.push('[')
            i += 1
            // Allow leading `]` or `^]` inside character class
            if i < b.len() && b[i] == b'^' {
                out.push('^')
                i += 1
            }
            if i < b.len() && b[i] == b']' {
                out.push(']')
                i += 1
            }
            continue
        }
        if (c == b'?' || c == b'+' || c == b'*') && i + 1 < b.len() && b[i + 1] == b'+' {
            out.push(c as char)
            i += 2
            continue
        }
        let next = nextCharBoundary(pattern, i)
        out.pushStr(&pattern[i..next])
        i = next
    }
    out
}

internal func compilePreRegex(pattern: &string) -> Result<Regex> {
    let norm = normalizePreTokenizerRegex(pattern)
    match Regex.new(norm.asStr()) {
        Ok(re) => Ok(re)
        Err(e) => Err(Error.fromRegex(e))
    }
}

/// Maps a raw byte `0..=255` to GPT-2's reversible printable Unicode scalar.
internal func byteToUnicodeChar(b: uint8) -> char {
    // Printable ranges kept verbatim: '!'..='~' (33..=126), 0xA1..=0xAC, 0xAE..=0xFF
    if (b >= 33 && b <= 126) || (b >= 0xA1 && b <= 0xAC) || (b >= 0xAE) {
        return char.fromU32(b as uint32).unwrap()
    }
    // Remapped bytes: 0..=32 (33 bytes), 127..=160 (34 bytes), 173 (1 byte) -> 256..=323
    var offset: uint32 = 0
    if b < 33 {
        offset = b as uint32
    } else if b >= 127 && b <= 160 {
        offset = 33 + (b as uint32 - 127)
    } else {
        // b == 173 (0xAD)
        offset = 67
    }
    char.fromU32(256 + offset).unwrap()
}

/// Inverse of `byteToUnicodeChar`. Returns `None` if `ch` is not in the 256-char alphabet.
internal func unicodeCharToByte(ch: char) -> Option<uint8> {
    let cp = ch as uint32
    if (cp >= 33 && cp <= 126) || (cp >= 0xA1 && cp <= 0xAC) || (cp >= 0xAE && cp <= 0xFF) {
        return Some(cp as uint8)
    }
    if cp >= 256 && cp <= 323 {
        let off = cp - 256
        if off < 33 {
            return Some(off as uint8)
        } else if off < 67 {
            return Some((127 + (off - 33)) as uint8)
        } else {
            return Some(173)
        }
    }
    None
}

/// Encodes raw UTF-8 bytes of `text` using the GPT-2 byte-level printable alphabet.
internal func bytesToByteLevel(bytes: &[uint8]) -> string {
    var out = String.withCapacity(bytes.len() * 2)
    var i: uint = 0
    while i < bytes.len() {
        out.push(byteToUnicodeChar(bytes[i]))
        i += 1
    }
    out
}

/// Decodes GPT-2 byte-level Unicode characters back into raw bytes.
/// Characters outside the 256-char table (e.g. unmapped special text) pass through as their UTF-8 bytes.
internal func byteLevelToBytes(text: &string, out: &mut Vec<uint8>) {
    var buf: [uint8; 4] = [0; 4]
    for ch in text.chars() {
        match unicodeCharToByte(ch) {
            Some(b) => out.push(b)
            None => {
                let s = ch.encodeUtf8(&mut buf[..])
                let sb = s.asBytes()
                var i: uint = 0
                while i < sb.len() {
                    out.push(sb[i])
                    i += 1
                }
            }
        }
    }
}

implement PreTokenizer {
    internal func preTokenize(&self, text: &string, baseOffset: uint) -> Vec<PreToken> {
        var initial: Vec<PreToken> = Vec.withCapacity(1)
        if !text.isEmpty() {
            initial.push(PreToken {
                text: String.from(text),
                start: baseOffset,
                end: baseOffset + text.len(),
            })
        }
        self.applyToList(initial)
    }

    internal func applyToList(&self, items: Vec<PreToken>) -> Vec<PreToken> {
        if items.isEmpty() {
            return items
        }
        match self {
            PreTokenizer.None => items
            PreTokenizer.Sequence(steps) => {
                var cur = items
                var i: uint = 0
                while i < steps.len() {
                    cur = steps[i].applyToList(cur)
                    i += 1
                }
                cur
            }
            PreTokenizer.SplitRegex { regex, behavior, invert } => {
                var out: Vec<PreToken> = Vec.withCapacity(items.len())
                var i: uint = 0
                while i < items.len() {
                    splitByRegex(&items[i], regex, *behavior, *invert, &mut out)
                    i += 1
                }
                out
            }
            PreTokenizer.SplitLiteral { pattern, behavior, invert } => {
                var out: Vec<PreToken> = Vec.withCapacity(items.len())
                var i: uint = 0
                while i < items.len() {
                    splitByLiteral(&items[i], pattern.asStr(), *behavior, *invert, &mut out)
                    i += 1
                }
                out
            }
            PreTokenizer.ByteLevel { addPrefixSpace, trimOffsets: _, useRegex, regex } => {
                var out: Vec<PreToken> = Vec.withCapacity(items.len() * 2)
                var i: uint = 0
                while i < items.len() {
                    let item = &items[i]
                    let prepared = if *addPrefixSpace && i == 0 && !item.text.startsWith(" ") {
                        var s = String.withCapacity(item.text.len() + 1)
                        s.push(' ')
                        s.pushStr(item.text.asStr())
                        s
                    } else {
                        item.text.clone()
                    }
                    if *useRegex {
                        if let Some(re) = regex {
                            for m in re.findIter(prepared.asStr()) {
                                let piece = m.asStr()
                                if !piece.isEmpty() {
                                    out.push(PreToken {
                                        text: bytesToByteLevel(piece.asBytes()),
                                        start: item.start + m.start(),
                                        end: item.start + m.end(),
                                    })
                                }
                            }
                        } else {
                            out.push(PreToken {
                                text: bytesToByteLevel(prepared.asBytes()),
                                start: item.start,
                                end: item.end,
                            })
                        }
                    } else {
                        out.push(PreToken {
                            text: bytesToByteLevel(prepared.asBytes()),
                            start: item.start,
                            end: item.end,
                        })
                    }
                    i += 1
                }
                out
            }
            PreTokenizer.Metaspace { replacement, prependScheme, split } => {
                var out: Vec<PreToken> = Vec.withCapacity(items.len() * 2)
                var repBuf: [uint8; 4] = [0; 4]
                let repStr = replacement.encodeUtf8(&mut repBuf[..])
                var i: uint = 0
                while i < items.len() {
                    let item = &items[i]
                    let doPrepend = match *prependScheme {
                        PrependScheme.Always => true
                        PrependScheme.First => i == 0
                        PrependScheme.Never => false
                    }
                    var replaced = String.withCapacity(item.text.len() + 4)
                    if doPrepend && !item.text.startsWith(" ") && !item.text.startsWith(repStr) {
                        replaced.push(*replacement)
                    }
                    for ch in item.text.chars() {
                        if ch == ' ' {
                            replaced.push(*replacement)
                        } else {
                            replaced.push(ch)
                        }
                    }
                    if !*split {
                        out.push(PreToken {
                            text: replaced,
                            start: item.start,
                            end: item.end,
                        })
                    } else {
                        // Split before each replacement char (keeping replacement attached to following piece)
                        let s = replaced.asStr()
                        var startPos: uint = 0
                        var curPos: uint = 0
                        while curPos < s.len() {
                            let nextPos = nextCharBoundary(s, curPos)
                            if curPos > startPos && &s[curPos..nextPos] == repStr {
                                out.push(PreToken {
                                    text: String.from(&s[startPos..curPos]),
                                    start: item.start,
                                    end: item.end,
                                })
                                startPos = curPos
                            }
                            curPos = nextPos
                        }
                        if startPos < s.len() {
                            out.push(PreToken {
                                text: String.from(&s[startPos..s.len()]),
                                start: item.start,
                                end: item.end,
                            })
                        }
                    }
                    i += 1
                }
                out
            }
            PreTokenizer.Digits { individualDigits } => {
                var out: Vec<PreToken> = Vec.withCapacity(items.len())
                var i: uint = 0
                while i < items.len() {
                    splitDigits(&items[i], *individualDigits, &mut out)
                    i += 1
                }
                out
            }
            PreTokenizer.Punctuation { behavior } => {
                var out: Vec<PreToken> = Vec.withCapacity(items.len())
                var i: uint = 0
                while i < items.len() {
                    splitPunctuation(&items[i], *behavior, &mut out)
                    i += 1
                }
                out
            }
            PreTokenizer.Whitespace { regex } => {
                var out: Vec<PreToken> = Vec.withCapacity(items.len())
                var i: uint = 0
                while i < items.len() {
                    let item = &items[i]
                    for m in regex.findIter(item.text.asStr()) {
                        out.push(PreToken {
                            text: String.from(m.asStr()),
                            start: item.start + m.start(),
                            end: item.start + m.end(),
                        })
                    }
                    i += 1
                }
                out
            }
            PreTokenizer.WhitespaceSplit => {
                var out: Vec<PreToken> = Vec.withCapacity(items.len())
                var i: uint = 0
                while i < items.len() {
                    splitOnWhitespace(&items[i], &mut out)
                    i += 1
                }
                out
            }
            PreTokenizer.Bert => {
                var out: Vec<PreToken> = Vec.withCapacity(items.len() * 2)
                var i: uint = 0
                while i < items.len() {
                    splitBert(&items[i], &mut out)
                    i += 1
                }
                out
            }
        }
    }
}

func emitSplitSpans(
    item: &PreToken,
    matches: &[(uint, uint)],
    behavior: SplitBehavior,
    invert: bool,
    out: &mut Vec<PreToken>,
) {
    let s = item.text.asStr()
    // Build raw (start, end, isMatch) segments covering 0..s.len()
    var segs: Vec<(uint, uint, bool)> = Vec.withCapacity(matches.len() * 2 + 1)
    var cur: uint = 0
    var mi: uint = 0
    while mi < matches.len() {
        let (ms, me) = matches[mi]
        if ms > cur {
            segs.push((cur, ms, invert))
        }
        if me > ms {
            segs.push((ms, me, !invert))
        }
        cur = me
        mi += 1
    }
    if cur < s.len() {
        segs.push((cur, s.len(), invert))
    }

    // Apply SplitBehavior over `isMatch` (true = delimiter match)
    match behavior {
        SplitBehavior.Removed => {
            var i: uint = 0
            while i < segs.len() {
                let (a, b, isDelim) = segs[i]
                if !isDelim && b > a {
                    out.push(PreToken { text: String.from(&s[a..b]), start: item.start + a, end: item.start + b })
                }
                i += 1
            }
        }
        SplitBehavior.Isolated => {
            var i: uint = 0
            while i < segs.len() {
                let (a, b, _) = segs[i]
                if b > a {
                    out.push(PreToken { text: String.from(&s[a..b]), start: item.start + a, end: item.start + b })
                }
                i += 1
            }
        }
        SplitBehavior.MergedWithPrevious => {
            var i: uint = 0
            while i < segs.len() {
                let (a, b, isDelim) = segs[i]
                if isDelim && !out.isEmpty() {
                    let last = out.len() - 1
                    out[last].text.pushStr(&s[a..b])
                    out[last].end = item.start + b
                } else if b > a {
                    out.push(PreToken { text: String.from(&s[a..b]), start: item.start + a, end: item.start + b })
                }
                i += 1
            }
        }
        SplitBehavior.MergedWithNext => {
            var pendingStart: Option<uint> = None
            var i: uint = 0
            while i < segs.len() {
                let (a, b, isDelim) = segs[i]
                if isDelim {
                    if pendingStart.isNone() {
                        pendingStart = Some(a)
                    }
                } else {
                    let startA = match pendingStart {
                        Some(ps) => ps
                        None => a
                    }
                    pendingStart = None
                    if b > startA {
                        out.push(PreToken {
                            text: String.from(&s[startA..b]),
                            start: item.start + startA,
                            end: item.start + b,
                        })
                    }
                }
                i += 1
            }
            if let Some(ps) = pendingStart {
                if s.len() > ps {
                    out.push(PreToken {
                        text: String.from(&s[ps..s.len()]),
                        start: item.start + ps,
                        end: item.start + s.len(),
                    })
                }
            }
        }
        SplitBehavior.Contiguous => {
            var i: uint = 0
            while i < segs.len() {
                let (a, var b, isDelim) = segs[i]
                while i + 1 < segs.len() && segs[i + 1].2 == isDelim {
                    i += 1
                    b = segs[i].1
                }
                if b > a {
                    out.push(PreToken { text: String.from(&s[a..b]), start: item.start + a, end: item.start + b })
                }
                i += 1
            }
        }
    }
}

func splitByRegex(
    item: &PreToken,
    regex: &Regex,
    behavior: SplitBehavior,
    invert: bool,
    out: &mut Vec<PreToken>,
) {
    var matches: Vec<(uint, uint)> = Vec.new()
    for m in regex.findIter(item.text.asStr()) {
        if m.end() > m.start() {
            matches.push((m.start(), m.end()))
        }
    }
    emitSplitSpans(item, matches.asSlice(), behavior, invert, out)
}

func splitByLiteral(
    item: &PreToken,
    pattern: &string,
    behavior: SplitBehavior,
    invert: bool,
    out: &mut Vec<PreToken>,
) {
    if pattern.isEmpty() {
        out.push(item.clone())
        return
    }
    var matches: Vec<(uint, uint)> = Vec.new()
    let hay = item.text.asBytes()
    let pat = pattern.asBytes()
    var i: uint = 0
    while i + pat.len() <= hay.len() {
        if bytesEq(&hay[i..i + pat.len()], pat) {
            matches.push((i, i + pat.len()))
            i += pat.len()
        } else {
            i = nextCharBoundary(item.text.asStr(), i)
        }
    }
    emitSplitSpans(item, matches.asSlice(), behavior, invert, out)
}

func splitDigits(item: &PreToken, individualDigits: bool, out: &mut Vec<PreToken>) {
    let s = item.text.asStr()
    var pos: uint = 0
    var curStart: uint = 0
    var inDigit = false
    while pos < s.len() {
        let next = nextCharBoundary(s, pos)
        let isD = match firstChar(&s[pos..next]) {
            Some(ch) => {
                let cp = ch as uint32
                cp >= 0x30 && cp <= 0x39
            }
            None => false
        }
        if isD {
            if !inDigit && pos > curStart {
                out.push(PreToken { text: String.from(&s[curStart..pos]), start: item.start + curStart, end: item.start + pos })
                curStart = pos
            }
            if individualDigits {
                out.push(PreToken { text: String.from(&s[pos..next]), start: item.start + pos, end: item.start + next })
                curStart = next
                inDigit = false
            } else {
                inDigit = true
            }
        } else {
            if inDigit && pos > curStart {
                out.push(PreToken { text: String.from(&s[curStart..pos]), start: item.start + curStart, end: item.start + pos })
                curStart = pos
            }
            inDigit = false
        }
        pos = next
    }
    if curStart < s.len() {
        out.push(PreToken { text: String.from(&s[curStart..s.len()]), start: item.start + curStart, end: item.start + s.len() })
    }
}

func splitPunctuation(item: &PreToken, behavior: SplitBehavior, out: &mut Vec<PreToken>) {
    let s = item.text.asStr()
    var matches: Vec<(uint, uint)> = Vec.new()
    var pos: uint = 0
    while pos < s.len() {
        let next = nextCharBoundary(s, pos)
        if let Some(ch) = firstChar(&s[pos..next]) {
            if isUnicodePunctuation(ch as uint32) {
                matches.push((pos, next))
            }
        }
        pos = next
    }
    emitSplitSpans(item, matches.asSlice(), behavior, false, out)
}

func splitOnWhitespace(item: &PreToken, out: &mut Vec<PreToken>) {
    let s = item.text.asStr()
    var pos: uint = 0
    var wordStart: Option<uint> = None
    while pos < s.len() {
        let next = nextCharBoundary(s, pos)
        let ws = match firstChar(&s[pos..next]) {
            Some(ch) => isUnicodeWhitespace(ch as uint32)
            None => false
        }
        if ws {
            if let Some(wsStart) = wordStart {
                out.push(PreToken { text: String.from(&s[wsStart..pos]), start: item.start + wsStart, end: item.start + pos })
                wordStart = None
            }
        } else if wordStart.isNone() {
            wordStart = Some(pos)
        }
        pos = next
    }
    if let Some(wsStart) = wordStart {
        out.push(PreToken { text: String.from(&s[wsStart..s.len()]), start: item.start + wsStart, end: item.start + s.len() })
    }
}

func splitBert(item: &PreToken, out: &mut Vec<PreToken>) {
    var words: Vec<PreToken> = Vec.new()
    splitOnWhitespace(item, &mut words)
    var i: uint = 0
    while i < words.len() {
        splitPunctuation(&words[i], SplitBehavior.Isolated, out)
        i += 1
    }
}
