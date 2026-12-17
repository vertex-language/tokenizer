/// Fast O(k log k) Byte-Pair Encoding (rank-merge, score-merge, and raw-byte Tiktoken).
package tokenizer

import { HashMap } from "collections"
import { Mutex } from "sync"

@derive(Clone, Copy)
struct BpeNode {
    id: uint32
    prev: int64
    next: int64
    alive: bool
    // Used in raw-byte Tiktoken mode to track byte slice within the piece
    byteStart: uint
    byteEnd: uint
}

@derive(Clone, Copy)
struct MergeCandidate {
    /// Lower `priority` wins (for rank merges: rank; for score merges: bit-ordered -score).
    priority: uint64
    left: uint
    right: uint
    mergedId: uint32
}

struct MinHeap {
    items: Vec<MergeCandidate>
}

implement MinHeap {
    func withCapacity(cap: uint) -> MinHeap {
        MinHeap { items: Vec.withCapacity(cap) }
    }

    func isEmpty(&self) -> bool { self.items.isEmpty() }

    func less(a: &MergeCandidate, b: &MergeCandidate) -> bool {
        if a.priority != b.priority {
            return a.priority < b.priority
        }
        a.left < b.left
    }

    func push(&mut self, c: MergeCandidate) {
        self.items.push(c)
        var i = self.items.len() - 1
        while i > 0 {
            let parent = (i - 1) / 2
            if MinHeap.less(&self.items[i], &self.items[parent]) {
                let tmp = self.items[i]
                self.items[i] = self.items[parent]
                self.items[parent] = tmp
                i = parent
            } else {
                break
            }
        }
    }

    func pop(&mut self) -> Option<MergeCandidate> {
        if self.items.isEmpty() {
            return None
        }
        let top = self.items[0]
        let last = self.items.pop().unwrap()
        if !self.items.isEmpty() {
            self.items[0] = last
            var i: uint = 0
            let n = self.items.len()
            while true {
                let l = 2 * i + 1
                let r = 2 * i + 2
                var best = i
                if l < n && MinHeap.less(&self.items[l], &self.items[best]) {
                    best = l
                }
                if r < n && MinHeap.less(&self.items[r], &self.items[best]) {
                    best = r
                }
                if best == i {
                    break
                }
                let tmp = self.items[i]
                self.items[i] = self.items[best]
                self.items[best] = tmp
                i = best
            }
        }
        Some(top)
    }
}

/// Converts a finite `float32` score into an order-reversing `uint64` key
/// (higher float score -> smaller `uint64` priority for the min-heap).
func scoreToMinKey(score: float32) -> uint64 {
    let bits = score.toBits()
    // Standard IEEE-754 float-to-sortable-uint32 mapping, then bitwise invert so larger = smaller key
    let ordered: uint32 = if (bits & 0x8000_0000) != 0 {
        !bits
    } else {
        bits ^ 0x8000_0000
    }
    (!ordered) as uint64
}

internal enum BpeMode {
    RankMerges
    ScoreMerges
    RawBytes
}

internal struct BpeModel {
    mode: BpeMode
    vocab: HashMap<string, uint32>
    idToToken: Vec<Option<string>>
    /// Pair key `((leftId as uint64) << 32) | (rightId as uint64)` -> `(rank, mergedId)`.
    merges: HashMap<uint64, (uint32, uint32)>
    /// Token log-scores for `ScoreMerges` mode (SentencePiece-style GGUF without merges).
    scores: Vec<float32>
    /// Raw byte vocab for `RawBytes` (Tiktoken) mode.
    rawVocab: HashMap<Vec<uint8>, uint32>
    rawIdToBytes: Vec<Option<Vec<uint8>>>
    byteVocab: [Option<uint32>; 256]
    /// `<0x00>`..`<0xFF>` token IDs when `byteFallback` is enabled.
    byteFallbackIds: [Option<uint32>; 256]
    byteFallback: bool
    unkId: Option<uint32>
    continuingSubwordPrefix: Option<string>
    endOfWordSuffix: Option<string>
    fuseUnk: bool
    ignoreMerges: bool
    cache: Mutex<HashMap<string, Vec<uint32>>>
    cacheCapacity: uint
}

implement BpeModel {
    internal func newRank(
        vocab: HashMap<string, uint32>,
        idToToken: Vec<Option<string>>,
        merges: HashMap<uint64, (uint32, uint32)>,
        unkId: Option<uint32>,
        continuingSubwordPrefix: Option<string>,
        endOfWordSuffix: Option<string>,
        fuseUnk: bool,
        byteFallback: bool,
        ignoreMerges: bool,
    ) -> BpeModel {
        let fb = buildByteFallbackTable(&vocab)
        BpeModel {
            mode: BpeMode.RankMerges,
            vocab,
            idToToken,
            merges,
            scores: Vec.new(),
            rawVocab: HashMap.new(),
            rawIdToBytes: Vec.new(),
            byteVocab: [None; 256],
            byteFallbackIds: fb,
            byteFallback,
            unkId,
            continuingSubwordPrefix,
            endOfWordSuffix,
            fuseUnk,
            ignoreMerges,
            cache: Mutex.new(HashMap.new()),
            cacheCapacity: DEFAULT_BPE_CACHE_CAPACITY,
        }
    }

    internal func newScore(
        vocab: HashMap<string, uint32>,
        idToToken: Vec<Option<string>>,
        scores: Vec<float32>,
        unkId: Option<uint32>,
        byteFallback: bool,
        ignoreMerges: bool,
    ) -> BpeModel {
        let fb = buildByteFallbackTable(&vocab)
        BpeModel {
            mode: BpeMode.ScoreMerges,
            vocab,
            idToToken,
            merges: HashMap.new(),
            scores,
            rawVocab: HashMap.new(),
            rawIdToBytes: Vec.new(),
            byteVocab: [None; 256],
            byteFallbackIds: fb,
            byteFallback,
            unkId,
            continuingSubwordPrefix: None,
            endOfWordSuffix: None,
            fuseUnk: false,
            ignoreMerges,
            cache: Mutex.new(HashMap.new()),
            cacheCapacity: DEFAULT_BPE_CACHE_CAPACITY,
        }
    }

    internal func newRawBytes(
        rawVocab: HashMap<Vec<uint8>, uint32>,
        rawIdToBytes: Vec<Option<Vec<uint8>>>,
        idToToken: Vec<Option<string>>,
    ) -> BpeModel {
        var byteVocab: [Option<uint32>; 256] = [None; 256]
        var b: uint = 0
        while b < 256 {
            let key = vec[b as uint8]
            if let Some(id) = rawVocab.get(&key) {
                byteVocab[b] = Some(*id)
            }
            b += 1
        }
        BpeModel {
            mode: BpeMode.RawBytes,
            vocab: HashMap.new(),
            idToToken,
            merges: HashMap.new(),
            scores: Vec.new(),
            rawVocab,
            rawIdToBytes,
            byteVocab,
            byteFallbackIds: [None; 256],
            byteFallback: false,
            unkId: None,
            continuingSubwordPrefix: None,
            endOfWordSuffix: None,
            fuseUnk: false,
            ignoreMerges: false,
            cache: Mutex.new(HashMap.new()),
            cacheCapacity: DEFAULT_BPE_CACHE_CAPACITY,
        }
    }

    internal func encodePiece(&self, piece: &string) -> Vec<uint32> {
        if piece.isEmpty() {
            return Vec.new()
        }
        // Check piece cache (skip for huge pieces to avoid bloating cache)
        let useCache = self.cacheCapacity > 0 && piece.len() <= 128
        if useCache {
            let guard = self.cache.lock()
            if let Some(cached) = guard.get(piece) {
                return cached.clone()
            }
        }

        let ids = match self.mode {
            BpeMode.RawBytes => self.encodeRawBytes(piece.asBytes())
            BpeMode.RankMerges => self.encodeRankPiece(piece)
            BpeMode.ScoreMerges => self.encodeScorePiece(piece)
        }

        if useCache {
            var guard = self.cache.lock()
            if guard.len() >= self.cacheCapacity {
                guard.clear()
            }
            guard.insert(String.from(piece), ids.clone())
        }
        ids
    }

    func encodeRawBytes(&self, bytes: &[uint8]) -> Vec<uint32> {
        if bytes.isEmpty() {
            return Vec.new()
        }
        // Fast path: whole piece already in rawVocab
        let whole = bytesToVec(bytes)
        if let Some(id) = self.rawVocab.get(&whole) {
            return vec[*id]
        }

        var nodes: Vec<BpeNode> = Vec.withCapacity(bytes.len())
        var i: uint = 0
        while i < bytes.len() {
            let id = match self.byteVocab[bytes[i] as uint] {
                Some(v) => v
                None => match self.unkId {
                    Some(u) => u
                    None => 0
                }
            }
            nodes.push(BpeNode {
                id,
                prev: if i == 0 { -1 } else { (i - 1) as int64 },
                next: if i + 1 == bytes.len() { -1 } else { (i + 1) as int64 },
                alive: true,
                byteStart: i,
                byteEnd: i + 1,
            })
            i += 1
        }

        var heap = MinHeap.withCapacity(nodes.len())
        var idx: uint = 0
        while idx + 1 < nodes.len() {
            self.pushRawCandidate(bytes, &nodes, idx, idx + 1, &mut heap)
            idx += 1
        }

        while let Some(cand) = heap.pop() {
            let l = cand.left
            let r = cand.right
            if !nodes[l].alive || !nodes[r].alive || nodes[l].next != (r as int64) {
                continue
            }
            // Verify span still maps to cand.mergedId
            let span = bytesToVec(&bytes[nodes[l].byteStart..nodes[r].byteEnd])
            match self.rawVocab.get(&span) {
                Some(curId) if *curId == cand.mergedId => {}
                _ => continue
            }
            // Merge right into left
            nodes[l].id = cand.mergedId
            nodes[l].byteEnd = nodes[r].byteEnd
            let rn = nodes[r].next
            nodes[l].next = rn
            nodes[r].alive = false
            if rn >= 0 {
                nodes[rn as uint].prev = l as int64
                self.pushRawCandidate(bytes, &nodes, l, rn as uint, &mut heap)
            }
            let lp = nodes[l].prev
            if lp >= 0 {
                self.pushRawCandidate(bytes, &nodes, lp as uint, l, &mut heap)
            }
        }

        collectAliveIds(&nodes)
    }

    func pushRawCandidate(
        &self,
        bytes: &[uint8],
        nodes: &Vec<BpeNode>,
        l: uint,
        r: uint,
        heap: &mut MinHeap,
    ) {
        let span = bytesToVec(&bytes[nodes[l].byteStart..nodes[r].byteEnd])
        if let Some(mergedId) = self.rawVocab.get(&span) {
            heap.push(MergeCandidate {
                priority: *mergedId as uint64,
                left: l,
                right: r,
                mergedId: *mergedId,
            })
        }
    }

    func buildInitialCharNodes(&self, piece: &string) -> Vec<BpeNode> {
        // Count characters first so we know first/last boundaries for prefix/suffix
        var charBounds: Vec<(uint, uint)> = Vec.withCapacity(piece.len())
        var pos: uint = 0
        while pos < piece.len() {
            let next = nextCharBoundary(piece, pos)
            charBounds.push((pos, next))
            pos = next
        }

        var rawIds: Vec<uint32> = Vec.withCapacity(charBounds.len())
        var lastWasUnk = false
        var ci: uint = 0
        while ci < charBounds.len() {
            let (cs, ce) = charBounds[ci]
            let slice = &piece[cs..ce]
            let lookup = buildCharPieceKey(
                slice,
                ci > 0,
                ci + 1 == charBounds.len(),
                &self.continuingSubwordPrefix,
                &self.endOfWordSuffix,
            )
            match self.vocab.get(lookup.asStr()) {
                Some(id) => {
                    rawIds.push(*id)
                    lastWasUnk = false
                }
                None => {
                    // Fallback: try bare char if prefix/suffix version wasn't found
                    if (ci > 0 && self.continuingSubwordPrefix.isSome())
                        || (ci + 1 == charBounds.len() && self.endOfWordSuffix.isSome())
                    {
                        if let Some(id) = self.vocab.get(slice) {
                            rawIds.push(*id)
                            lastWasUnk = false
                            ci += 1
                            continue
                        }
                    }
                    if self.byteFallback {
                        let sb = slice.asBytes()
                        var bi: uint = 0
                        var allMapped = true
                        while bi < sb.len() {
                            if self.byteFallbackIds[sb[bi] as uint].isNone() {
                                allMapped = false
                                break
                            }
                            bi += 1
                        }
                        if allMapped {
                            bi = 0
                            while bi < sb.len() {
                                rawIds.push(self.byteFallbackIds[sb[bi] as uint].unwrap())
                                bi += 1
                            }
                            lastWasUnk = false
                            ci += 1
                            continue
                        }
                    }
                    if let Some(uid) = self.unkId {
                        if !self.fuseUnk || !lastWasUnk {
                            rawIds.push(uid)
                        }
                        lastWasUnk = true
                    }
                }
            }
            ci += 1
        }

        var nodes: Vec<BpeNode> = Vec.withCapacity(rawIds.len())
        var i: uint = 0
        while i < rawIds.len() {
            nodes.push(BpeNode {
                id: rawIds[i],
                prev: if i == 0 { -1 } else { (i - 1) as int64 },
                next: if i + 1 == rawIds.len() { -1 } else { (i + 1) as int64 },
                alive: true,
                byteStart: 0,
                byteEnd: 0,
            })
            i += 1
        }
        nodes
    }

    func encodeRankPiece(&self, piece: &string) -> Vec<uint32> {
        if self.ignoreMerges {
            if let Some(id) = self.vocab.get(piece) {
                return vec[*id]
            }
        }
        var nodes = self.buildInitialCharNodes(piece)
        if nodes.len() <= 1 {
            return collectAliveIds(&nodes)
        }

        var heap = MinHeap.withCapacity(nodes.len())
        var i: uint = 0
        while i + 1 < nodes.len() {
            self.pushRankCandidate(&nodes, i, i + 1, &mut heap)
            i += 1
        }

        while let Some(cand) = heap.pop() {
            let l = cand.left
            let r = cand.right
            if !nodes[l].alive || !nodes[r].alive || nodes[l].next != (r as int64) {
                continue
            }
            let key = pairKey(nodes[l].id, nodes[r].id)
            match self.merges.get(&key) {
                Some((rank, mid)) if (*rank as uint64) == cand.priority && *mid == cand.mergedId => {}
                _ => continue
            }
            nodes[l].id = cand.mergedId
            let rn = nodes[r].next
            nodes[l].next = rn
            nodes[r].alive = false
            if rn >= 0 {
                nodes[rn as uint].prev = l as int64
                self.pushRankCandidate(&nodes, l, rn as uint, &mut heap)
            }
            let lp = nodes[l].prev
            if lp >= 0 {
                self.pushRankCandidate(&nodes, lp as uint, l, &mut heap)
            }
        }

        collectAliveIds(&nodes)
    }

    func pushRankCandidate(&self, nodes: &Vec<BpeNode>, l: uint, r: uint, heap: &mut MinHeap) {
        let key = pairKey(nodes[l].id, nodes[r].id)
        if let Some((rank, mergedId)) = self.merges.get(&key) {
            heap.push(MergeCandidate {
                priority: *rank as uint64,
                left: l,
                right: r,
                mergedId: *mergedId,
            })
        }
    }

    func encodeScorePiece(&self, piece: &string) -> Vec<uint32> {
        if self.ignoreMerges {
            if let Some(id) = self.vocab.get(piece) {
                return vec[*id]
            }
        }
        var nodes = self.buildInitialCharNodes(piece)
        if nodes.len() <= 1 {
            return collectAliveIds(&nodes)
        }

        var heap = MinHeap.withCapacity(nodes.len())
        var i: uint = 0
        while i + 1 < nodes.len() {
            self.pushScoreCandidate(&nodes, i, i + 1, &mut heap)
            i += 1
        }

        while let Some(cand) = heap.pop() {
            let l = cand.left
            let r = cand.right
            if !nodes[l].alive || !nodes[r].alive || nodes[l].next != (r as int64) {
                continue
            }
            match self.lookupConcatToken(nodes[l].id, nodes[r].id) {
                Some(mid) if mid == cand.mergedId => {}
                _ => continue
            }
            nodes[l].id = cand.mergedId
            let rn = nodes[r].next
            nodes[l].next = rn
            nodes[r].alive = false
            if rn >= 0 {
                nodes[rn as uint].prev = l as int64
                self.pushScoreCandidate(&nodes, l, rn as uint, &mut heap)
            }
            let lp = nodes[l].prev
            if lp >= 0 {
                self.pushScoreCandidate(&nodes, lp as uint, l, &mut heap)
            }
        }

        collectAliveIds(&nodes)
    }

    func lookupConcatToken(&self, leftId: uint32, rightId: uint32) -> Option<uint32> {
        let lIdx = leftId as uint
        let rIdx = rightId as uint
        if lIdx >= self.idToToken.len() || rIdx >= self.idToToken.len() {
            return None
        }
        let Some(lt) = &self.idToToken[lIdx] else { return None }
        let Some(rt) = &self.idToToken[rIdx] else { return None }
        var combined = String.withCapacity(lt.len() + rt.len())
        combined.pushStr(lt.asStr())
        combined.pushStr(rt.asStr())
        self.vocab.get(combined.asStr()).copied()
    }

    func pushScoreCandidate(&self, nodes: &Vec<BpeNode>, l: uint, r: uint, heap: &mut MinHeap) {
        if let Some(mergedId) = self.lookupConcatToken(nodes[l].id, nodes[r].id) {
            let idx = mergedId as uint
            let score = if idx < self.scores.len() { self.scores[idx] } else { 0.0 }
            heap.push(MergeCandidate {
                priority: scoreToMinKey(score),
                left: l,
                right: r,
                mergedId,
            })
        }
    }
}

internal func pairKey(leftId: uint32, rightId: uint32) -> uint64 {
    ((leftId as uint64) << 32) | (rightId as uint64)
}

func buildCharPieceKey(
    ch: &string,
    isContinuation: bool,
    isLast: bool,
    contPrefix: &Option<string>,
    endSuffix: &Option<string>,
) -> string {
    var out = String.withCapacity(ch.len() + 8)
    if isContinuation {
        if let Some(p) = contPrefix {
            out.pushStr(p.asStr())
        }
    }
    out.pushStr(ch)
    if isLast {
        if let Some(s) = endSuffix {
            out.pushStr(s.asStr())
        }
    }
    out
}

func collectAliveIds(nodes: &Vec<BpeNode>) -> Vec<uint32> {
    var out: Vec<uint32> = Vec.new()
    var cur: int64 = if nodes.isEmpty() { -1 } else { 0 }
    while cur >= 0 {
        let idx = cur as uint
        out.push(nodes[idx].id)
        cur = nodes[idx].next
    }
    out
}

internal func bytesToVec(bytes: &[uint8]) -> Vec<uint8> {
    var out: Vec<uint8> = Vec.withCapacity(bytes.len())
    var i: uint = 0
    while i < bytes.len() {
        out.push(bytes[i])
        i += 1
    }
    out
}

internal func buildByteFallbackTable(vocab: &HashMap<string, uint32>) -> [Option<uint32>; 256] {
    var table: [Option<uint32>; 256] = [None; 256]
    var b: uint = 0
    while b < 256 {
        let upper = formatByteToken(b as uint8, true)
        if let Some(id) = vocab.get(upper.asStr()) {
            table[b] = Some(*id)
        } else {
            let lower = formatByteToken(b as uint8, false)
            if let Some(id) = vocab.get(lower.asStr()) {
                table[b] = Some(*id)
            }
        }
        b += 1
    }
    table
}

internal func formatByteToken(b: uint8, uppercase: bool) -> string {
    let hex: &[uint8] = if uppercase { b"0123456789ABCDEF" } else { b"0123456789abcdef" }
    var s = String.withCapacity(6)
    s.pushStr("<0x")
    s.push(hex[(b >> 4) as uint] as char)
    s.push(hex[(b & 0x0F) as uint] as char)
    s.push('>')
    s
}

/// Parses `<0xNN>` (case-insensitive hex) into `Some(byte)`.
internal func parseByteFallbackToken(tok: &string) -> Option<uint8> {
    let b = tok.asBytes()
    if b.len() != 6 || b[0] != b'<' || b[1] != b'0' || (b[2] != b'x' && b[2] != b'X') || b[5] != b'>' {
        return None
    }
    let hi = hexVal(b[3])?
    let lo = hexVal(b[4])?
    Some((hi << 4) | lo)
}

func hexVal(c: uint8) -> Option<uint8> {
    if c >= b'0' && c <= b'9' { return Some(c - b'0') }
    if c >= b'a' && c <= b'f' { return Some(c - b'a' + 10) }
    if c >= b'A' && c <= b'F' { return Some(c - b'A' + 10) }
    None
}
