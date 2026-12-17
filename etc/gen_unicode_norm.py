#!/usr/bin/env python3
"""Generate compact Unicode normalization & character classification tables for Vertex.

Produces `unicode_norm.vs` with:
  - Canonical Combining Class (CCC) table
  - Full canonical (NFD) and compatibility (NFKD) decomposition tables
  - Primary canonical composition pair table (for NFC / NFKC)
  - Hangul algorithmic decomposition & composition (U+AC00..U+D7A3)
  - Unicode Nonspacing Mark (`Mn`) range table (for StripAccents)
  - Simple Unicode lowercase mapping table
  - Unicode punctuation & whitespace helpers for BERT / SentencePiece normalizers
"""
import os
import unicodedata

OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "unicode_norm.vs")

HANGUL_SBASE = 0xAC00
HANGUL_SCOUNT = 11172


def collect_ranges(pred):
    ranges = []
    start = None
    prev = None
    for cp in range(0, 0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        if pred(cp):
            if start is None:
                start = cp
                prev = cp
            elif cp == prev + 1:
                prev = cp
            else:
                ranges.append((start, prev))
                start = cp
                prev = cp
        else:
            if start is not None:
                ranges.append((start, prev))
                start = None
                prev = None
    if start is not None:
        ranges.append((start, prev))
    return ranges


def fmt_u32_array(name, values, cols=10):
    lines = [f"static {name}: [uint32; {len(values)}] = ["]
    for i in range(0, len(values), cols):
        chunk = ", ".join(f"0x{v:X}" for v in values[i:i + cols])
        lines.append(f"    {chunk},")
    lines.append("]")
    return "\n".join(lines)


def fmt_u64_array(name, values, cols=6):
    lines = [f"static {name}: [uint64; {len(values)}] = ["]
    for i in range(0, len(values), cols):
        chunk = ", ".join(f"0x{v:X}" for v in values[i:i + cols])
        lines.append(f"    {chunk},")
    lines.append("]")
    return "\n".join(lines)


def main():
    # 1. CCC entries: pack (cp << 8) | ccc into uint32 (since cp <= 0x10FFFF fits in 21 bits)
    ccc_packed = []
    # 2. Canonical (NFD) and Compatibility (NFKD) full decompositions (skip Hangul)
    #    Index entry: (cp, offset, len) packed as:
    #      keys: [uint32] sorted codepoints
    #      meta: [uint32] (offset << 8) | len
    #      data: [uint32] flat sequence of decomposed codepoints
    nfd_keys = []
    nfd_meta = []
    nfd_data = []

    nfkd_keys = []
    nfkd_meta = []
    nfkd_data = []

    # 3. Primary canonical compositions (non-Hangul):
    #    pair_key = (a << 21) | b (fits in uint64), sorted, paired with composite uint32.
    comp_pairs = []

    # 4. Simple lowercase mappings (non-ASCII): (cp, lower_cp) flat pairs
    lower_pairs = []

    for cp in range(0, 0x110000):
        if 0xD800 <= cp <= 0xDFFF:
            continue
        ch = chr(cp)

        ccc = unicodedata.combining(ch)
        if ccc != 0:
            ccc_packed.append((cp << 8) | ccc)

        if cp >= 0x80:
            lo = ch.lower()
            if len(lo) == 1 and ord(lo) != cp:
                lower_pairs.append(cp)
                lower_pairs.append(ord(lo))

        if HANGUL_SBASE <= cp < HANGUL_SBASE + HANGUL_SCOUNT:
            continue

        d_nfd = unicodedata.normalize("NFD", ch)
        if len(d_nfd) != 1 or ord(d_nfd[0]) != cp:
            off = len(nfd_data)
            cps = [ord(c) for c in d_nfd]
            nfd_keys.append(cp)
            nfd_meta.append((off << 8) | len(cps))
            nfd_data.extend(cps)

        d_nfkd = unicodedata.normalize("NFKD", ch)
        if len(d_nfkd) != 1 or ord(d_nfkd[0]) != cp:
            # Only store in nfkd table if different from nfd (or always store so lookup is 1 binary search)
            off = len(nfkd_data)
            cps = [ord(c) for c in d_nfkd]
            nfkd_keys.append(cp)
            nfkd_meta.append((off << 8) | len(cps))
            nfkd_data.extend(cps)

        # Primary canonical composition: check raw 2-char canonical decomposition
        raw = unicodedata.decomposition(ch)
        if raw and not raw.startswith("<"):
            parts = raw.split()
            if len(parts) == 2:
                a = int(parts[0], 16)
                b = int(parts[1], 16)
                # Confirm not in Composition Exclusion list by round-tripping NFC
                if unicodedata.normalize("NFC", chr(a) + chr(b)) == ch:
                    comp_pairs.append(((a << 21) | b, cp))

    comp_pairs.sort(key=lambda x: x[0])
    comp_keys = [k for k, _ in comp_pairs]
    comp_vals = [v for _, v in comp_pairs]

    mn_ranges = collect_ranges(lambda cp: unicodedata.category(chr(cp)) == "Mn")
    mn_flat = [x for pair in mn_ranges for x in pair]

    punct_ranges = collect_ranges(lambda cp: unicodedata.category(chr(cp)).startswith("P"))
    punct_flat = [x for pair in punct_ranges for x in pair]

    ws_ranges = collect_ranges(lambda cp: unicodedata.category(chr(cp)) == "Zs" or cp in (9, 10, 11, 12, 13, 0x85, 0x2028, 0x2029))
    ws_flat = [x for pair in ws_ranges for x in pair]

    print(
        f"Generated Unicode {unicodedata.unidata_version}: "
        f"ccc={len(ccc_packed)}, nfd={len(nfd_keys)}({len(nfd_data)}), "
        f"nfkd={len(nfkd_keys)}({len(nfkd_data)}), comp={len(comp_keys)}, "
        f"lower={len(lower_pairs)//2}, mn={len(mn_ranges)}, punct={len(punct_ranges)}"
    )

    code = f"""// Auto-generated by etc/gen_unicode_norm.py (Unicode {unicodedata.unidata_version}).
// Do not edit by hand.
package tokenizer

const HANGUL_SBASE: uint32 = 0xAC00
const HANGUL_LBASE: uint32 = 0x1100
const HANGUL_VBASE: uint32 = 0x1161
const HANGUL_TBASE: uint32 = 0x11A7
const HANGUL_LCOUNT: uint32 = 19
const HANGUL_VCOUNT: uint32 = 21
const HANGUL_TCOUNT: uint32 = 28
const HANGUL_NCOUNT: uint32 = 588
const HANGUL_SCOUNT: uint32 = 11172

{fmt_u32_array("CCC_PACKED", ccc_packed)}

{fmt_u32_array("NFD_KEYS", nfd_keys)}

{fmt_u32_array("NFD_META", nfd_meta)}

{fmt_u32_array("NFD_DATA", nfd_data)}

{fmt_u32_array("NFKD_KEYS", nfkd_keys)}

{fmt_u32_array("NFKD_META", nfkd_meta)}

{fmt_u32_array("NFKD_DATA", nfkd_data)}

{fmt_u64_array("COMP_KEYS", comp_keys)}

{fmt_u32_array("COMP_VALS", comp_vals)}

{fmt_u32_array("LOWER_PAIRS", lower_pairs)}

{fmt_u32_array("CAT_MN_RANGES", mn_flat)}

{fmt_u32_array("CAT_P_RANGES", punct_flat)}

{fmt_u32_array("WS_RANGES", ws_flat)}

internal func combiningClass(cp: uint32) -> uint8 {{
    if cp < 0x0300 {{
        return 0
    }}
    var lo: uint = 0
    var hi = CCC_PACKED.len()
    while lo < hi {{
        let mid = (lo + hi) / 2
        let entry = CCC_PACKED[mid]
        let key = entry >> 8
        if key < cp {{
            lo = mid + 1
        }} else if key > cp {{
            hi = mid
        }} else {{
            return (entry & 0xFF) as uint8
        }}
    }}
    0
}}

internal func inRangeTable(table: &[uint32], cp: uint32) -> bool {{
    var lo: uint = 0
    var hi = table.len() / 2
    while lo < hi {{
        let mid = (lo + hi) / 2
        let s = table[2 * mid]
        let e = table[2 * mid + 1]
        if cp < s {{
            hi = mid
        }} else if cp > e {{
            lo = mid + 1
        }} else {{
            return true
        }}
    }}
    false
}}

internal func isNonspacingMark(cp: uint32) -> bool {{
    if cp < 0x0300 {{
        return false
    }}
    inRangeTable(&CAT_MN_RANGES[..], cp)
}}

internal func isUnicodePunctuation(cp: uint32) -> bool {{
    if cp < 0x80 {{
        return (cp >= 33 && cp <= 47)
            || (cp >= 58 && cp <= 64)
            || (cp >= 91 && cp <= 96)
            || (cp >= 123 && cp <= 126)
    }}
    inRangeTable(&CAT_P_RANGES[..], cp)
}}

internal func isUnicodeWhitespace(cp: uint32) -> bool {{
    if cp < 0x80 {{
        return cp == 32 || (cp >= 9 && cp <= 13)
    }}
    inRangeTable(&WS_RANGES[..], cp)
}}

internal func isAlnumUnicode(cp: uint32) -> bool {{
    if cp < 0x80 {{
        return (cp >= 0x30 && cp <= 0x39)
            || (cp >= 0x41 && cp <= 0x5A)
            || (cp >= 0x61 && cp <= 0x7A)
            || cp == 0x5F
    }}
    !isUnicodeWhitespace(cp) && !isUnicodePunctuation(cp)
}}

internal func toLowerChar(cp: uint32) -> uint32 {{
    if cp < 0x80 {{
        if cp >= 0x41 && cp <= 0x5A {{
            return cp + 32
        }}
        return cp
    }}
    var lo: uint = 0
    var hi = LOWER_PAIRS.len() / 2
    while lo < hi {{
        let mid = (lo + hi) / 2
        let key = LOWER_PAIRS[2 * mid]
        if key < cp {{
            lo = mid + 1
        }} else if key > cp {{
            hi = mid
        }} else {{
            return LOWER_PAIRS[2 * mid + 1]
        }}
    }}
    cp
}}

internal func toLowercase(s: &string) -> string {{
    var out = String.withCapacity(s.len())
    for ch in s.chars() {{
        let lo = toLowerChar(ch as uint32)
        if let Some(c) = char.fromU32(lo) {{
            out.push(c)
        }} else {{
            out.push(ch)
        }}
    }}
    out
}}

internal func decomposeOne(cp: uint32, compat: bool, out: &mut Vec<uint32>) {{
    if cp < 0x80 {{
        out.push(cp)
        return
    }}
    if cp >= HANGUL_SBASE && cp < HANGUL_SBASE + HANGUL_SCOUNT {{
        let sIndex = cp - HANGUL_SBASE
        let l = HANGUL_LBASE + sIndex / HANGUL_NCOUNT
        let v = HANGUL_VBASE + (sIndex % HANGUL_NCOUNT) / HANGUL_TCOUNT
        let t = HANGUL_TBASE + sIndex % HANGUL_TCOUNT
        out.push(l)
        out.push(v)
        if t != HANGUL_TBASE {{
            out.push(t)
        }}
        return
    }}
    let keys = if compat {{ &NFKD_KEYS[..] }} else {{ &NFD_KEYS[..] }}
    let meta = if compat {{ &NFKD_META[..] }} else {{ &NFD_META[..] }}
    let data = if compat {{ &NFKD_DATA[..] }} else {{ &NFD_DATA[..] }}
    var lo: uint = 0
    var hi = keys.len()
    while lo < hi {{
        let mid = (lo + hi) / 2
        let k = keys[mid]
        if k < cp {{
            lo = mid + 1
        }} else if k > cp {{
            hi = mid
        }} else {{
            let m = meta[mid]
            let off = (m >> 8) as uint
            let cnt = (m & 0xFF) as uint
            var i: uint = 0
            while i < cnt {{
                out.push(data[off + i])
                i += 1
            }}
            return
        }}
    }}
    out.push(cp)
}}

internal func canonicalOrder(buf: &mut [uint32]) {{
    // Insertion sort contiguous runs of non-zero CCC codepoints
    var i: uint = 1
    while i < buf.len() {{
        let ccc = combiningClass(buf[i])
        if ccc == 0 {{
            i += 1
            continue
        }}
        var j = i
        while j > 0 {{
            let prevCcc = combiningClass(buf[j - 1])
            if prevCcc > ccc {{
                let tmp = buf[j]
                buf[j] = buf[j - 1]
                buf[j - 1] = tmp
                j -= 1
            }} else {{
                break
            }}
        }}
        i += 1
    }}
}}

internal func composePair(a: uint32, b: uint32) -> Option<uint32> {{
    // Hangul L + V -> LV
    if a >= HANGUL_LBASE && a < HANGUL_LBASE + HANGUL_LCOUNT && b >= HANGUL_VBASE && b < HANGUL_VBASE + HANGUL_VCOUNT {{
        let lIdx = a - HANGUL_LBASE
        let vIdx = b - HANGUL_VBASE
        return Some(HANGUL_SBASE + (lIdx * HANGUL_VCOUNT + vIdx) * HANGUL_TCOUNT)
    }}
    // Hangul LV + T -> LVT
    if a >= HANGUL_SBASE && a < HANGUL_SBASE + HANGUL_SCOUNT && (a - HANGUL_SBASE) % HANGUL_TCOUNT == 0 {{
        if b > HANGUL_TBASE && b < HANGUL_TBASE + HANGUL_TCOUNT {{
            return Some(a + (b - HANGUL_TBASE))
        }}
    }}
    let target: uint64 = ((a as uint64) << 21) | (b as uint64)
    var lo: uint = 0
    var hi = COMP_KEYS.len()
    while lo < hi {{
        let mid = (lo + hi) / 2
        let k = COMP_KEYS[mid]
        if k < target {{
            lo = mid + 1
        }} else if k > target {{
            hi = mid
        }} else {{
            return Some(COMP_VALS[mid])
        }}
    }}
    None
}}

internal func canonicalCompose(buf: &mut Vec<uint32>) {{
    if buf.len() < 2 {{
        return
    }}
    var starterIdx: Option<uint> = None
    var lastCcc: uint8 = 0
    var writeIdx: uint = 0
    var readIdx: uint = 0
    while readIdx < buf.len() {{
        let ch = buf[readIdx]
        let ccc = combiningClass(ch)
        var composed = false
        if let Some(sIdx) = starterIdx {{
            if lastCcc == 0 || lastCcc < ccc {{
                if let Some(c) = composePair(buf[sIdx], ch) {{
                    buf[sIdx] = c
                    composed = true
                }}
            }}
        }}
        if !composed {{
            if ccc == 0 {{
                starterIdx = Some(writeIdx)
                lastCcc = 0
            }} else {{
                lastCcc = ccc
            }}
            buf[writeIdx] = ch
            writeIdx += 1
        }}
        readIdx += 1
    }}
    buf.truncate(writeIdx)
}}

internal func normalizeUnicode(s: &string, compat: bool, compose: bool) -> string {{
    // Fast path for pure ASCII strings (always normalized in NFD/NFC/NFKD/NFKC)
    var asciiOnly = true
    let bytes = s.asBytes()
    var bi: uint = 0
    while bi < bytes.len() {{
        if bytes[bi] >= 0x80 {{
            asciiOnly = false
            break
        }}
        bi += 1
    }}
    if asciiOnly {{
        return String.from(s)
    }}
    var buf: Vec<uint32> = Vec.withCapacity(s.len())
    for ch in s.chars() {{
        decomposeOne(ch as uint32, compat, &mut buf)
    }}
    canonicalOrder(buf.asMutSlice())
    if compose {{
        canonicalCompose(&mut buf)
    }}
    var out = String.withCapacity(s.len())
    var i: uint = 0
    while i < buf.len() {{
        if let Some(c) = char.fromU32(buf[i]) {{
            out.push(c)
        }}
        i += 1
    }}
    out
}}

internal func normalizeNfd(s: &string) -> string {{ normalizeUnicode(s, false, false) }}
internal func normalizeNfc(s: &string) -> string {{ normalizeUnicode(s, false, true) }}
internal func normalizeNfkd(s: &string) -> string {{ normalizeUnicode(s, true, false) }}
internal func normalizeNfkc(s: &string) -> string {{ normalizeUnicode(s, true, true) }}

internal func stripAccents(s: &string) -> string {{
    let decomposed = normalizeNfd(s)
    var out = String.withCapacity(decomposed.len())
    for ch in decomposed.chars() {{
        if !isNonspacingMark(ch as uint32) {{
            out.push(ch)
        }}
    }}
    out
}}
"""
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write(code)
    print(f"Wrote {OUT_PATH} ({len(code)} bytes)")


if __name__ == "__main__":
    main()
