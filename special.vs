/// Added & special token matching via a byte-level prefix trie.
package tokenizer

import { HashMap } from "collections"

@derive(Clone, Debug)
public struct AddedToken {
    public id: uint32
    public content: string
    public singleWord: bool
    public lstrip: bool
    public rstrip: bool
    public normalized: bool
    public special: bool
}

implement AddedToken {
    public func new(id: uint32, content: &string, special: bool) -> AddedToken {
        AddedToken {
            id,
            content: String.from(content),
            singleWord: false,
            lstrip: false,
            rstrip: false,
            normalized: false,
            special,
        }
    }
}

internal enum TextSegment {
    Text { text: string; start: uint; end: uint }
    Added { id: uint32; content: string; special: bool; start: uint; end: uint }
}

struct TrieNode {
    edges: Vec<(uint8, uint)> // sorted by byte for binary search
    tokenIdx: Option<uint>    // index into matcher.tokens
}

internal struct SpecialMatcher {
    tokens: Vec<AddedToken>
    nodes: Vec<TrieNode>
    hasAny: bool
    specialIds: HashMap<uint32, bool>
}

implement SpecialMatcher {
    internal func empty() -> SpecialMatcher {
        var nodes: Vec<TrieNode> = Vec.withCapacity(1)
        nodes.push(TrieNode { edges: Vec.new(), tokenIdx: None })
        SpecialMatcher {
            tokens: Vec.new(),
            nodes,
            hasAny: false,
            specialIds: HashMap.new(),
        }
    }

    internal func build(added: Vec<AddedToken>, normalizedOnly: bool) -> SpecialMatcher {
        var m = SpecialMatcher.empty()
        var i: uint = 0
        while i < added.len() {
            let tok = &added[i]
            if tok.special {
                m.specialIds.insert(tok.id, true)
            }
            if tok.normalized == normalizedOnly && !tok.content.isEmpty() {
                let idx = m.tokens.len()
                m.tokens.push(tok.clone())
                m.insertIntoTrie(tok.content.asBytes(), idx)
                m.hasAny = true
            }
            i += 1
        }
        m
    }

    internal func isEmpty(&self) -> bool { !self.hasAny }

    internal func isSpecialId(&self, id: uint32) -> bool {
        self.specialIds.containsKey(&id)
    }

    func insertIntoTrie(&mut self, bytes: &[uint8], tokenIdx: uint) {
        var cur: uint = 0
        var i: uint = 0
        while i < bytes.len() {
            let b = bytes[i]
            match self.findEdge(cur, b) {
                Some(next) => {
                    cur = next
                }
                None => {
                    let next = self.nodes.len()
                    self.nodes.push(TrieNode { edges: Vec.new(), tokenIdx: None })
                    self.addEdge(cur, b, next)
                    cur = next
                }
            }
            i += 1
        }
        // Keep first registered token if duplicate content exists
        if self.nodes[cur].tokenIdx.isNone() {
            self.nodes[cur].tokenIdx = Some(tokenIdx)
        }
    }

    func findEdge(&self, nodeIdx: uint, b: uint8) -> Option<uint> {
        let edges = self.nodes[nodeIdx].edges.asSlice()
        var lo: uint = 0
        var hi = edges.len()
        while lo < hi {
            let mid = (lo + hi) / 2
            let eb = edges[mid].0
            if eb < b {
                lo = mid + 1
            } else if eb > b {
                hi = mid
            } else {
                return Some(edges[mid].1)
            }
        }
        None
    }

    func addEdge(&mut self, nodeIdx: uint, b: uint8, next: uint) {
        let edges = &mut self.nodes[nodeIdx].edges
        var pos: uint = 0
        while pos < edges.len() && edges[pos].0 < b {
            pos += 1
        }
        edges.insert(pos, (b, next))
    }

    /// Splits `text` (at base offset `baseOffset`) into alternating plain text and
    /// matched added tokens using longest-match-first left-to-right scanning.
    internal func split(&self, text: &string, baseOffset: uint) -> Vec<TextSegment> {
        var out: Vec<TextSegment> = Vec.new()
        if !self.hasAny || text.isEmpty() {
            if !text.isEmpty() {
                out.push(TextSegment.Text {
                    text: String.from(text),
                    start: baseOffset,
                    end: baseOffset + text.len(),
                })
            }
            return out
        }

        let bytes = text.asBytes()
        var pos: uint = 0
        var textStart: uint = 0

        while pos < bytes.len() {
            // Walk trie from `pos` for longest valid match
            var cur: uint = 0
            var scan = pos
            var bestIdx: Option<uint> = None
            var bestEnd: uint = pos

            while scan < bytes.len() {
                match self.findEdge(cur, bytes[scan]) {
                    Some(nxt) => {
                        cur = nxt
                        scan += 1
                        if let Some(tIdx) = self.nodes[cur].tokenIdx {
                            let tok = &self.tokens[tIdx]
                            if !tok.singleWord || checkWordBoundaries(text, pos, scan) {
                                bestIdx = Some(tIdx)
                                bestEnd = scan
                            }
                        }
                    }
                    None => break
                }
            }

            if let Some(tIdx) = bestIdx {
                let tok = &self.tokens[tIdx]
                var matchStart = pos
                var matchEnd = bestEnd

                if tok.lstrip {
                    while matchStart > textStart && isAsciiOrSpaceBefore(text, matchStart) {
                        matchStart = prevCharBoundary(text, matchStart)
                    }
                }
                if tok.rstrip {
                    while matchEnd < bytes.len() && isSpaceAt(text, matchEnd) {
                        matchEnd = nextCharBoundary(text, matchEnd)
                    }
                }

                if matchStart > textStart {
                    out.push(TextSegment.Text {
                        text: String.from(&text[textStart..matchStart]),
                        start: baseOffset + textStart,
                        end: baseOffset + matchStart,
                    })
                }
                out.push(TextSegment.Added {
                    id: tok.id,
                    content: tok.content.clone(),
                    special: tok.special,
                    start: baseOffset + matchStart,
                    end: baseOffset + matchEnd,
                })
                pos = matchEnd
                textStart = matchEnd
            } else {
                pos = nextCharBoundary(text, pos)
            }
        }

        if textStart < bytes.len() {
            out.push(TextSegment.Text {
                text: String.from(&text[textStart..bytes.len()]),
                start: baseOffset + textStart,
                end: baseOffset + bytes.len(),
            })
        }
        out
    }
}

func checkWordBoundaries(text: &string, start: uint, end: uint) -> bool {
    if start > 0 {
        let prevIdx = prevCharBoundary(text, start)
        if let Some(ch) = firstChar(&text[prevIdx..start]) {
            if isAlnumUnicode(ch as uint32) {
                return false
            }
        }
    }
    if end < text.len() {
        if let Some(ch) = firstChar(&text[end..text.len()]) {
            if isAlnumUnicode(ch as uint32) {
                return false
            }
        }
    }
    true
}

func firstChar(s: &string) -> Option<char> {
    for ch in s.chars() {
        return Some(ch)
    }
    None
}

func isAsciiOrSpaceBefore(text: &string, pos: uint) -> bool {
    if pos == 0 { return false }
    let prev = prevCharBoundary(text, pos)
    match firstChar(&text[prev..pos]) {
        Some(ch) => isUnicodeWhitespace(ch as uint32)
        None => false
    }
}

func isSpaceAt(text: &string, pos: uint) -> bool {
    if pos >= text.len() { return false }
    match firstChar(&text[pos..text.len()]) {
        Some(ch) => isUnicodeWhitespace(ch as uint32)
        None => false
    }
}

internal func nextCharBoundary(s: &string, idx: uint) -> uint {
    let b = s.asBytes()
    if idx >= b.len() { return b.len() }
    var i = idx + 1
    while i < b.len() && (b[i] & 0xC0) == 0x80 {
        i += 1
    }
    i
}

internal func prevCharBoundary(s: &string, idx: uint) -> uint {
    let b = s.asBytes()
    if idx == 0 { return 0 }
    var i = idx - 1
    while i > 0 && (b[i] & 0xC0) == 0x80 {
        i -= 1
    }
    i
}
