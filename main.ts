// Nonogram solver v2: exact line DP to a fixed point, full probing
// (both values tried, agreed cells fixed), whole-placement branching
// when a line has few placements, else single-cell branching on the most
// balanced unknown cell. Deterministic: every budget is counted in
// line-solves, never in wall time. Node 22, builtins only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const UNK = 0, FIL = 1, EMP = 2, CAPN = 1e9;
let work = 0, limit = Infinity, over = false;
// Stamp array for the changed-cell union inside probing.
const SEEN = new Uint8Array(10000);
let seenTag = 1;
// Shared scratch (one line is deduced at a time, never re-entrant).
// DP tables are stored per block-count column: column j is a dense array
// over positions, so every sweep walks memory sequentially.
const NCOL = 40, NLEN = 71;
const FWC = [], BWC = [], FCC = [], BCC = [];
for (let j = 0; j < NCOL; j++) {
  FWC.push(new Uint8Array(NLEN)); BWC.push(new Uint8Array(NLEN));
  FCC.push(new Float64Array(NLEN)); BCC.push(new Float64Array(NLEN));
}
const LN = new Int8Array(70), FR = new Int32Array(NLEN), BR = new Int32Array(NLEN);
const FF = new Int32Array(NLEN);
const COV = new Int32Array(NLEN), DC = new Float64Array(NLEN);
const CF = new Float64Array(NLEN), CE = new Float64Array(NLEN);

function parsePuzzle(text) {
  const ls = text.trim().split('\n');
  const [W, H] = ls[0].split(' ').map(Number);
  const clue = (s) => (s.trim() === '0' ? [] : s.trim().split(' ').map(Number));
  return { W, H, rows: ls.slice(1, 1 + H).map(clue), cols: ls.slice(1 + H, 1 + H + W).map(clue) };
}

class Puz {
  constructor(p) {
    this.W = p.W; this.H = p.H; this.rows = p.rows; this.cols = p.cols;
    this.g = new Int8Array(p.W * p.H);
    this.q = []; this.qh = 0; this.inQ = new Uint8Array(p.H + p.W);
    this.chg = []; this.rec = false; this.touched = [];
    this.ln = LN; this.fr = FR; this.br = BR; this.ff = FF;
    this.fwc = FWC; this.bwc = BWC; this.fcc = FCC; this.bcc = BCC;
    this.cov = COV; this.dc = DC; this.cF = CF; this.cE = CE;
  }
  clone() {
    const p = new Puz({ W: this.W, H: this.H, rows: this.rows, cols: this.cols });
    p.g.set(this.g);
    return p;
  }
  enq(id) { if (!this.inQ[id]) { this.inQ[id] = 1; this.q.push(id); } }
  setCell(pos, v) {
    const cur = this.g[pos];
    if (cur === UNK) {
      this.g[pos] = v;
      if (this.rec) this.chg.push(pos);
      this.enq(Math.floor(pos / this.W));
      this.enq(this.H + (pos % this.W));
      return true;
    }
    return cur === v;
  }
  solved() { for (let i = 0; i < this.g.length; i++) if (this.g[i] === UNK) return false; return true; }

  load(id) {
    const row = id < this.H, idx = row ? id : id - this.H;
    const n = row ? this.W : this.H, b = row ? this.rows[idx] : this.cols[idx];
    const g = this.g, W = this.W, ln = this.ln;
    for (let i = 0; i < n; i++) ln[i] = row ? g[idx * W + i] : g[i * W + idx];
    const fr = this.fr, br = this.br, ff = this.ff;
    fr[0] = 0;
    for (let i = 0; i < n; i++) fr[i + 1] = ln[i] !== EMP ? fr[i] + 1 : 0;
    br[n] = 0;
    for (let i = n - 1; i >= 0; i--) br[i] = ln[i] !== EMP ? br[i + 1] + 1 : 0;
    ff[0] = 0;
    for (let i = 0; i < n; i++) ff[i + 1] = ff[i] + (ln[i] === FIL ? 1 : 0);
    this.cn = n; this.cb = b; this.ck = b.length; this.crow = row; this.cidx = idx;
  }
  posOf(c) { return this.crow ? this.cidx * this.W + c : c * this.W + this.cidx; }
  // Exact line deduction: forward/backward feasibility tables, then fix
  // every cell that can only be one value. False = contradiction.
  deduce(id) {
    this.load(id);
    const n = this.cn, b = this.cb, k = this.ck, ln = this.ln;
    const fr = this.fr, br = this.br, fwc = this.fwc, bwc = this.bwc;
    // Forward columns: fwc[j][i] = first j blocks fit in the first i cells.
    const c0 = fwc[0];
    c0[0] = 1;
    for (let i = 1; i <= n; i++) c0[i] = ln[i - 1] !== FIL && c0[i - 1] ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const cj = fwc[j], pj = fwc[j - 1], bl = b[j - 1];
      cj[0] = 0;
      for (let i = 1; i <= n; i++) {
        let v = ln[i - 1] !== FIL && cj[i - 1] ? 1 : 0;
        if (!v && i >= bl && fr[i] >= bl) {
          if (i - bl === 0) { if (j === 1) v = 1; }
          else if (ln[i - bl - 1] !== FIL && pj[i - bl - 1]) v = 1;
        }
        cj[i] = v;
      }
    }
    if (!fwc[k][n]) return false;
    // Backward columns: bwc[j][i] = blocks j.. fit in cells [i, n).
    // The last column (no blocks left) is 1 exactly where the rest can be empty.
    const ck = bwc[k];
    ck[n] = 1;
    for (let i = n - 1; i >= 0; i--) ck[i] = ln[i] !== FIL && ck[i + 1] ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const cj = bwc[j], nj = bwc[j + 1], bl = b[j];
      cj[n] = 0;
      for (let i = n - 1; i >= 0; i--) {
        let v = ln[i] !== FIL && cj[i + 1] ? 1 : 0;
        if (!v && i + bl <= n && br[i] >= bl) {
          if (i + bl === n) { if (j === k - 1) v = 1; }
          else if (ln[i + bl] !== FIL && nj[i + bl + 1]) v = 1;
        }
        cj[i] = v;
      }
    }
    // One pass over feasible block placements marks every cell some
    // placement fills, via a difference array; empty-ability is read
    // straight off the forward/backward columns.
    const cov = this.cov;
    for (let i = 0; i <= n; i++) cov[i] = 0;
    for (let j = 0; j < k; j++) {
      const bl = b[j], pj = fwc[j], nj = bwc[j + 1];
      for (let s = 0; s + bl <= n; s++) {
        if (fr[s + bl] < bl) continue;
        const pre = s === 0 ? (j === 0 ? 1 : 0) : (ln[s - 1] !== FIL && pj[s - 1] ? 1 : 0);
        if (!pre) continue;
        const e2 = s + bl;
        const suf = e2 === n ? (j + 1 === k ? 1 : 0) : (ln[e2] !== FIL && nj[e2 + 1] ? 1 : 0);
        if (suf) { cov[s]++; cov[e2]--; }
      }
    }
    let run = 0;
    for (let c = 0; c < n; c++) {
      run += cov[c];
      if (ln[c] !== UNK) continue;
      let e = 0;
      for (let j = 0; j <= k; j++) if (fwc[j][c] && bwc[j][c + 1]) { e = 1; break; }
      const f = run > 0 ? 1 : 0;
      if (!e && !f) return false;
      if (!e) { if (!this.setCell(this.posOf(c), FIL)) return false; }
      else if (!f) { if (!this.setCell(this.posOf(c), EMP)) return false; }
    }
    return true;
  }

  propagate() {
    this.touched.length = 0;
    while (this.qh < this.q.length) {
      const id = this.q[this.qh++]; this.inQ[id] = 0;
      this.touched.push(id);
      if (++work > limit) { over = true; return false; }
      if (!this.deduce(id)) return false;
    }
    if (this.qh > 512) { this.q.splice(0, this.qh); this.qh = 0; }
    return true;
  }
  lineUnk(id) {
    this.load(id);
    let u = 0;
    for (let i = 0; i < this.cn; i++) if (this.ln[i] === UNK) u++;
    return u;
  }
  // Unknown cells of the most constrained lines first (fewest unknowns).
  topCells(maxCells) {
    const ls = [];
    for (let id = 0; id < this.H + this.W; id++) {
      const u = this.lineUnk(id);
      if (u > 0) ls.push([u, id]);
    }
    ls.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    const out = [];
    for (const [, id] of ls) {
      this.load(id);
      for (let c = 0; c < this.cn; c++) {
        if (this.ln[c] === UNK) { out.push(this.posOf(c)); if (out.length >= maxCells) return out; }
      }
    }
    return out;
  }

  // Counting DP for the loaded line: number of consistent placements
  // (capped), needed to pick a balanced branching cell. 0 = infeasible.
  countLine(id) {
    this.load(id);
    const n = this.cn, b = this.cb, k = this.ck, ln = this.ln;
    const fr = this.fr, br = this.br, fcc = this.fcc, bcc = this.bcc;
    const c0 = fcc[0];
    c0[0] = 1;
    for (let i = 1; i <= n; i++) c0[i] = ln[i - 1] !== FIL ? c0[i - 1] : 0;
    for (let j = 1; j <= k; j++) {
      const cj = fcc[j], pj = fcc[j - 1], bl = b[j - 1];
      cj[0] = 0;
      for (let i = 1; i <= n; i++) {
        let v = ln[i - 1] !== FIL ? cj[i - 1] : 0;
        if (i >= bl && fr[i] >= bl) {
          if (i - bl === 0) { if (j === 1) v += 1; }
          else if (ln[i - bl - 1] !== FIL) v += pj[i - bl - 1];
        }
        cj[i] = Math.min(v, CAPN);
      }
    }
    if (!fcc[k][n]) return 0;
    const ck = bcc[k];
    ck[n] = 1;
    for (let i = n - 1; i >= 0; i--) ck[i] = ln[i] !== FIL ? ck[i + 1] : 0;
    for (let j = k - 1; j >= 0; j--) {
      const cj = bcc[j], nj = bcc[j + 1], bl = b[j];
      cj[n] = 0;
      for (let i = n - 1; i >= 0; i--) {
        let v = ln[i] !== FIL ? cj[i + 1] : 0;
        if (i + bl <= n && br[i] >= bl) {
          if (i + bl === n) { if (j === k - 1) v += 1; }
          else if (ln[i + bl] !== FIL) v += nj[i + bl + 1];
        }
        cj[i] = Math.min(v, CAPN);
      }
    }
    return fcc[k][n];
  }

  // Per-cell placement counts for the line countLine just ran, from one
  // pass over feasible block placements (difference array) plus the
  // empty-counts read off the counting tables.
  lineCellCounts() {
    const n = this.cn, b = this.cb, k = this.ck, ln = this.ln;
    const fr = this.fr, fcc = this.fcc, bcc = this.bcc, df = this.dc;
    for (let i = 0; i <= n; i++) df[i] = 0;
    for (let j = 0; j < k; j++) {
      const bl = b[j], pj = fcc[j], nj = bcc[j + 1];
      for (let s = 0; s + bl <= n; s++) {
        if (fr[s + bl] < bl) continue;
        const pre = s === 0 ? (j === 0 ? 1 : 0) : (ln[s - 1] !== FIL ? pj[s - 1] : 0);
        if (!pre) continue;
        const e2 = s + bl;
        const suf = e2 === n ? (j + 1 === k ? 1 : 0) : (ln[e2] !== FIL ? nj[e2 + 1] : 0);
        const w = pre * suf;
        if (w) { df[s] += w; df[e2] -= w; }
      }
    }
    let run = 0;
    for (let c = 0; c < n; c++) {
      run += df[c];
      this.cF[c] = Math.min(run, CAPN);
      let e = 0;
      if (ln[c] !== FIL) for (let j = 0; j <= k; j++) {
        e += fcc[j][c] * bcc[j][c + 1];
        if (e >= CAPN) { e = CAPN; break; }
      }
      this.cE[c] = e;
    }
  }
  // Best branching cell: among the 6 most constrained lines, the unknown
  // cell with the most balanced filled/empty placement split. Null = solved.
  pickCell() {
    const ls = [];
    for (let id = 0; id < this.H + this.W; id++) {
      const u = this.lineUnk(id);
      if (u > 0) ls.push([u, id]);
    }
    if (ls.length === 0) return null;
    ls.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    let best = null, bestScore = -1, bestW = Infinity;
    for (const [, id] of ls.slice(0, 1)) {
      work += 2;
      if (work > limit) { over = true; return { bad: true }; }
      const ways = this.countLine(id);
      if (!ways) return { bad: true };
      this.lineCellCounts();
      for (let c = 0; c < this.cn; c++) {
        if (this.ln[c] !== UNK) continue;
        const f = this.cF[c], e = this.cE[c];
        const score = Math.min(f, e) / ways;
        if (score > bestScore + 1e-12 || (Math.abs(score - bestScore) <= 1e-12 && ways < bestW)) {
          bestScore = score; bestW = ways;
          best = { pos: this.posOf(c), first: f >= e ? FIL : EMP };
        }
      }
    }
    return best;
  }

  // The most constrained line (fewest unknowns, then fewest placements):
  // if it has few placements, branch on whole placements instead of cells.
  placeBranch(cap) {
    const ls = [];
    for (let id = 0; id < this.H + this.W; id++) {
      const u = this.lineUnk(id);
      if (u > 0) ls.push([u, id]);
    }
    if (ls.length === 0) return null;
    ls.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    let best = null;
    for (const [, id] of ls.slice(0, 3)) {
      work += 2;
      if (work > limit) { over = true; return null; }
      const ways = this.countLine(id);
      if (!ways) return null;
      if (!best || ways < best.ways) best = { id, ways };
    }
    if (!best || best.ways > cap || best.ways <= 1) return null;
    const placements = this.enumLine(best.id, cap);
    if (!placements) return null;
    const row = best.id < this.H, idx = row ? best.id : best.id - this.H;
    return { row, idx, placements };
  }
  // All placements of the loaded line consistent with its known cells
  // (null when there are more than cap). Deterministic order.
  enumLine(id, cap) {
    this.countLine(id);
    const n = this.cn, b = this.cb, k = this.ck, ln = this.ln;
    const fr = this.fr, ff = this.ff, fcc = this.fcc, bcc = this.bcc;
    const out = [];
    const cur = new Int8Array(n);
    const rec = (j, pos) => {
      if (out.length > cap) return;
      if (j === k) {
        if (ff[n] - ff[Math.min(pos, n)] !== 0) return;
        out.push(cur.slice());
        return;
      }
      const bl = b[j];
      for (let s = pos; s + bl <= n; s++) {
        if (out.length > cap) return;
        if (fr[s + bl] < bl) continue;
        if (ff[s] - ff[pos] !== 0) continue;
        const pre = s === 0 ? (j === 0 ? 1 : 0) : (ln[s - 1] !== FIL ? fcc[j][s - 1] : 0);
        if (!pre) continue;
        const e2 = s + bl;
        const suf = e2 === n ? (j + 1 === k ? 1 : 0) : (ln[e2] !== FIL ? bcc[j + 1][e2 + 1] : 0);
        if (!suf) continue;
        for (let t = s; t < e2; t++) cur[t] = 1;
        rec(j + 1, e2 + 1);
        for (let t = s; t < e2; t++) cur[t] = 0;
      }
    };
    rec(0, 0);
    if (out.length > cap) return null;
    return out;
  }

  // Unknown cells in lines the last propagate touched (the branch's
  // cascade): the only cells whose probe outcome can have changed.
  hotCells(maxCells) {
    if (seenTag > 250) { SEEN.fill(0); seenTag = 1; }
    const tag = seenTag++;
    const out = [];
    for (const id of this.touched) {
      if (id < this.H) {
        for (let x = 0; x < this.W; x++) {
          const pos = id * this.W + x;
          if (this.g[pos] === UNK && SEEN[pos] !== tag) {
            SEEN[pos] = tag; out.push(pos);
            if (out.length >= maxCells) return out;
          }
        }
      } else {
        const x = id - this.H;
        for (let y = 0; y < this.H; y++) {
          const pos = y * this.W + x;
          if (this.g[pos] === UNK && SEEN[pos] !== tag) {
            SEEN[pos] = tag; out.push(pos);
            if (out.length >= maxCells) return out;
          }
        }
      }
    }
    return out;
  }
  // Full probing: for each unknown cell, try both values; a contradiction
  // fixes the cell, and cells both trials agree on are fixed too. A trial
  // that solves ends the puzzle. Stops on the probe budget (true) or a
  // real contradiction (false).
  fullProbe(maxCells, budget, maxPasses = 6, cellList = null) {
    for (let pass = 0; pass < maxPasses; pass++) {
      if (over || work > budget) return true;
      let moved = false;
      const cells = cellList || this.topCells(maxCells);
      for (const pos of cells) {
        if (over || work > budget) return true;
        if (this.g[pos] !== UNK) continue;
        const ta = this.clone();
        ta.setCell(pos, FIL);
        ta.chg.length = 0; ta.rec = true;
        const aOk = ta.propagate();
        ta.rec = false;
        if (over) return true;
        if (aOk && ta.solved()) { this.g.set(ta.g); return true; }
        const tb = this.clone();
        tb.setCell(pos, EMP);
        tb.chg.length = 0; tb.rec = true;
        const bOk = tb.propagate();
        tb.rec = false;
        if (over) return true;
        if (bOk && tb.solved()) { this.g.set(tb.g); return true; }
        if (!aOk && !bOk) return false;
        if (!aOk) {
          if (!this.setCell(pos, EMP)) return false;
          moved = true;
          if (!this.propagate()) { if (over) return true; return false; }
        } else if (!bOk) {
          if (!this.setCell(pos, FIL)) return false;
          moved = true;
          if (!this.propagate()) { if (over) return true; return false; }
        } else {
          // Only cells a trial changed can be agreed on: intersect the
          // two trials' change lists instead of scanning the whole grid.
          if (seenTag > 250) { SEEN.fill(0); seenTag = 1; }
          const tag = seenTag++;
          const union = [];
          for (const i of ta.chg) if (SEEN[i] !== tag) { SEEN[i] = tag; union.push(i); }
          for (const i of tb.chg) if (SEEN[i] !== tag) { SEEN[i] = tag; union.push(i); }
          let changed = false;
          for (const i of union) {
            if (this.g[i] === UNK && ta.g[i] !== UNK && ta.g[i] === tb.g[i]) {
              this.g[i] = ta.g[i];
              this.enq(Math.floor(i / this.W));
              this.enq(this.H + (i % this.W));
              changed = true;
            }
          }
          if (changed) {
            moved = true;
            if (!this.propagate()) { if (over) return true; return false; }
          }
        }
        if (over) return true;
      }
      if (!moved) break;
    }
    return true;
  }
}

function dfs(pz, depth) {
  if (over || depth > 800) return null;
  if (!pz.propagate()) return null;
  if (over) return null;
  if (depth >= 1 && !pz.solved()) {
    const hot = pz.hotCells(800);
    if (hot.length > 0 && !pz.fullProbe(800, work + 60000, 4, hot)) return null;
    if (over) return null;
    if (pz.solved()) return pz.g;
  }
  const pb = pz.placeBranch(128);
  if (pb) {
    for (const pl of pb.placements) {
      const child = pz.clone();
      let ok = true;
      for (let c = 0; c < pl.length; c++) {
        const pos = pb.row ? pb.idx * child.W + c : c * child.W + pb.idx;
        if (!child.setCell(pos, pl[c] === 1 ? FIL : EMP)) { ok = false; break; }
      }
      if (!ok) continue;
      const r = dfs(child, depth + 1);
      if (r) return r;
      if (over) return null;
    }
    return null;
  }
  const pick = pz.pickCell();
  if (pick && pick.bad) return null;
  if (!pick) return pz.g;
  for (const v of [pick.first, 3 - pick.first]) {
    const child = pz.clone();
    if (!child.setCell(pick.pos, v)) continue;
    const r = dfs(child, depth + 1);
    if (r) return r;
    if (over) return null;
  }
  return null;
}

function solveOne(p, id) {
  over = false;
  const cells = p.W * p.H;
  const cap = cells <= 900 ? 150000 : cells <= 2600 ? 150000 : 60000;
  limit = Math.min(work + cap, 1500000);
  const pz = new Puz(p);
  for (let id = 0; id < p.H + p.W; id++) pz.enq(id);
  const ok0 = pz.propagate();
  const unkOf = () => { let u = 0; for (const v of pz.g) if (v === UNK) u++; return u; };
  if (ok0 && !over && !pz.solved()) {
    // Sample probe: one full pass over all unknown cells. If it fixes
    // little, the puzzle resists probing and gets only a short search;
    // if it fixes a lot, it is probing-friendly: full probe, bigger budget.
    const u0 = unkOf();
    pz.fullProbe(100000, work + 150000, 1);
    const u1 = unkOf();
    if (!pz.solved() && !over && u1 < u0 * 0.95) {
      limit = Math.min(limit + 1400000, 1500000);
      pz.fullProbe(100000, work + 400000, 6);
    }
  }
  let ans = null;
  if (!over && !pz.solved()) ans = dfs(pz, 0);
  if (ans) return ans;
  if (!over && pz.solved()) return pz.g;
  return pz.g;
}

for (const id of readdirSync(IN).sort()) {
  const p = parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
  const grid = solveOne(p, id);
  const lines = [];
  for (let y = 0; y < p.H; y++) {
    let s = '';
    for (let x = 0; x < p.W; x++) s += grid[y * p.W + x] === FIL ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), lines.join('\n') + '\n');
}
