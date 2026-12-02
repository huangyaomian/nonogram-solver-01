// Nonogram solver: exact line reasoning plus backtracking search.
//
// A line is settled by two dynamic programs over its clue blocks: one
// running left to right, one right to left. A cell is fixed when every
// placement consistent with the known cells agrees on it. Lines are
// re-settled through a queue until nothing moves. When settling stalls,
// the search branches on the placements of the line with the fewest
// fitting placements, trying them all when there are few, or a uniform
// random sample when there are many; each branch fixes a whole line at
// once. Work is budgeted by counting solver steps, never by the clock,
// so two runs write identical bytes.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// One puzzle: width, height, row clues then column clues.
function readPuzzle(text: string) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (s: string) => (s.trim() === '0' ? [] : s.trim().split(/\s+/).map(Number));
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < h; y++) rows.push(clue(lines[1 + y]));
  for (let x = 0; x < w; x++) cols.push(clue(lines[1 + h + x]));
  return { w, h, rows, cols };
}

// Scratch space, reused so the hot paths allocate nothing.
const MAXN = 72;
const MAXK = 40;
const MAXP = 8192;
const SAMPLE_N = 64;
const fwd = new Uint8Array((MAXN + 1) * (MAXK + 1));
const bwd = new Uint8Array((MAXN + 1) * (MAXK + 1));
const cnt = new Int32Array((MAXN + 1) * (MAXK + 1));
const blocked = new Int16Array(MAXN + 1);
const filledPref = new Int16Array(MAXN + 1);
const clearTail = new Uint8Array(MAXN + 1);
const mayFill = new Uint8Array(MAXN);
const mayEmpty = new Uint8Array(MAXN);
const span = new Int16Array(MAXN + 1);
const stripCells = new Uint8Array(MAXN);
const stripFixed = new Int16Array(MAXN);
const queue = new Int32Array(8192);
const queued = new Uint8Array(160);
const bc = new Float64Array((MAXN + 2) * (MAXK + 1));
const placeCur = new Uint8Array(MAXN);
const placeBuf = new Uint8Array((MAXP + 1) * MAXN);
const startsBuf = new Int16Array(MAXN);
const weightsBuf = new Float64Array(MAXN);

// Deterministic randomness, seeded from the puzzle text itself, so two
// runs on the same set take the same decisions. Never the clock.
let randA = 1;
function seedRand(text: string): void {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) { h ^= text.charCodeAt(i); h = Math.imul(h, 0x01000193); }
  randA = h >>> 0 || 1;
}
function rand(): number {
  randA |= 0;
  randA = (randA + 0x6d2b79f5) | 0;
  let t = Math.imul(randA ^ (randA >>> 15), 1 | randA);
  t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
  return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
}

// Fill the forward/backward placement tables for one line, plus the
// prefix counts the placement routines read. fwd[i][j] says the first j
// blocks fit in the first i cells; bwd[i][j] says blocks j onward fit in
// the cells from i on.
function analyze(clue: number[], cells: Uint8Array, n: number): void {
  const K = clue.length;
  const S = K + 1;
  blocked[0] = 0;
  filledPref[0] = 0;
  for (let i = 0; i < n; i++) {
    blocked[i + 1] = blocked[i] + (cells[i] === EMPTY ? 1 : 0);
    filledPref[i + 1] = filledPref[i] + (cells[i] === FILLED ? 1 : 0);
  }
  clearTail[n] = 1;
  for (let i = n - 1; i >= 0; i--) clearTail[i] = cells[i] !== FILLED && clearTail[i + 1] ? 1 : 0;
  fwd.fill(0, 0, S);
  fwd[0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= K; j++) {
      let v = 0;
      if (cells[i - 1] !== FILLED && fwd[(i - 1) * S + j]) v = 1;
      if (!v && j > 0) {
        const b = clue[j - 1];
        const s = i - b;
        if (s >= 0 && blocked[i] - blocked[s] === 0) {
          if (s === 0) { if (j === 1) v = 1; }
          else if (cells[s - 1] !== FILLED && fwd[(s - 1) * S + j - 1]) v = 1;
        }
      }
      fwd[i * S + j] = v;
    }
  }
  bwd.fill(0, n * S, (n + 1) * S);
  bwd[n * S + K] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = K; j >= 0; j--) {
      let v = 0;
      if (cells[i] !== FILLED && bwd[(i + 1) * S + j]) v = 1;
      if (!v && j < K) {
        const b = clue[j];
        const e = i + b;
        if (e <= n && blocked[e] - blocked[i] === 0) {
          if (j === K - 1) { if (clearTail[e]) v = 1; }
          else if (e < n && cells[e] !== FILLED && bwd[(e + 1) * S + j + 1]) v = 1;
        }
      }
      bwd[i * S + j] = v;
    }
  }
}

// Settle one line in place. `changed` collects the indices this call
// fixed. Returns the count fixed, or -1 when no placement of the clue
// fits the known cells any more.
function settleLine(clue: number[], cells: Uint8Array, n: number, changed: Int16Array): number {
  const K = clue.length;
  const S = K + 1;
  analyze(clue, cells, n);
  if (!fwd[n * S + K]) return -1;
  for (let i = 0; i < n; i++) {
    let e = 0;
    for (let j = 0; j <= K; j++) {
      if (fwd[i * S + j] && bwd[(i + 1) * S + j]) { e = 1; break; }
    }
    mayEmpty[i] = e;
  }
  for (let i = 0; i <= n; i++) span[i] = 0;
  for (let j = 0; j < K; j++) {
    const b = clue[j];
    for (let s = 0; s + b <= n; s++) {
      let ok = 0;
      if (s === 0) { if (j === 0) ok = 1; }
      else if (cells[s - 1] !== FILLED && fwd[(s - 1) * S + j]) ok = 1;
      if (ok && blocked[s + b] - blocked[s] === 0) {
        if (j === K - 1) { if (clearTail[s + b]) { span[s]++; span[s + b]--; } }
        else if (s + b < n && cells[s + b] !== FILLED && bwd[(s + b + 1) * S + j + 1]) { span[s]++; span[s + b]--; }
      }
    }
  }
  let run = 0;
  for (let i = 0; i < n; i++) {
    run += span[i];
    mayFill[i] = run > 0 ? 1 : 0;
  }
  let fixed = 0;
  for (let i = 0; i < n; i++) {
    const c = cells[i];
    if (c === UNKNOWN) {
      if (mayFill[i] && !mayEmpty[i]) { cells[i] = FILLED; changed[fixed++] = i; }
      else if (!mayFill[i] && mayEmpty[i]) { cells[i] = EMPTY; changed[fixed++] = i; }
      else if (!mayFill[i] && !mayEmpty[i]) return -1;
    } else if (c === FILLED) {
      if (!mayFill[i]) return -1;
    } else if (!mayEmpty[i]) return -1;
  }
  return fixed;
}

// How many placements of the clue fit the known cells, capped at cap + 1
// (so a return above cap means "more than cap"). Call right after
// analyze() on the same line.
function countPlacements(clue: number[], cells: Uint8Array, n: number, cap: number): number {
  const K = clue.length;
  const S = K + 1;
  cnt.fill(0, 0, S);
  cnt[0] = 1;
  for (let i = 1; i <= n; i++) {
    for (let j = 0; j <= K; j++) {
      let v = 0;
      if (cells[i - 1] !== FILLED) v += cnt[(i - 1) * S + j];
      if (j > 0) {
        const b = clue[j - 1];
        const s = i - b;
        if (s >= 0 && blocked[i] - blocked[s] === 0) {
          if (s === 0) { if (j === 1) v += 1; }
          else if (cells[s - 1] !== FILLED) v += cnt[(s - 1) * S + j - 1];
        }
      }
      cnt[i * S + j] = v > cap ? cap + 1 : v;
    }
  }
  return cnt[n * S + K];
}

// Write every fitting placement of the clue into placeBuf, one row of n
// cells (1 filled, 0 empty) each, and return how many. Stops early and
// returns cap + 1 once more than cap placements exist. Call right after
// analyze() on the same line.
function genPlacements(clue: number[], cells: Uint8Array, n: number, cap: number): number {
  const K = clue.length;
  const S = K + 1;
  let found = 0;
  const rec = (j: number, pos: number): void => {
    if (found > cap) return;
    if (j === K) {
      if (clearTail[pos]) {
        placeBuf.set(placeCur.subarray(0, n), found * MAXN);
        found++;
      }
      return;
    }
    if (!bwd[pos * S + j]) return;
    const b = clue[j];
    for (let s = pos; s + b <= n; s++) {
      if (filledPref[s] - filledPref[pos] !== 0) continue;
      if (blocked[s + b] - blocked[s] !== 0) continue;
      if (j === K - 1) {
        if (!clearTail[s + b]) continue;
      } else {
        if (cells[s + b] === FILLED) continue;
        if (!bwd[(s + b + 1) * S + j + 1]) continue;
      }
      for (let t = s; t < s + b; t++) placeCur[t] = 1;
      rec(j + 1, j === K - 1 ? s + b : s + b + 1);
      for (let t = s; t < s + b; t++) placeCur[t] = 0;
      if (found > cap) return;
    }
  };
  placeCur.fill(0, 0, n);
  rec(0, 0);
  return found;
}

// Backward completion counts for uniform placement sampling: bc[i][j] is
// the number of ways to place blocks j onward in the cells from i on,
// capped. Call right after analyze() on the same line.
function buildBackCounts(clue: number[], cells: Uint8Array, n: number): void {
  const K = clue.length;
  const S = K + 1;
  const CAP = 1e9;
  bc.fill(0, n * S, (n + 1) * S);
  bc[n * S + K] = 1;
  for (let i = n - 1; i >= 0; i--) {
    for (let j = K; j >= 0; j--) {
      let v = 0;
      if (cells[i] !== FILLED) v += bc[(i + 1) * S + j];
      if (j < K) {
        const b = clue[j];
        const e = i + b;
        if (e <= n && blocked[e] - blocked[i] === 0) {
          if (j === K - 1) { if (clearTail[e]) v += 1; }
          else if (e < n && cells[e] !== FILLED) v += bc[(e + 1) * S + j + 1];
        }
      }
      bc[i * S + j] = v > CAP ? CAP : v;
    }
  }
}

// Draw one placement of the clue, uniformly among all fitting ones,
// into out (1 filled, 0 empty). Needs buildBackCounts() run first on the
// same line. Returns false when no placement fits.
function drawPlacement(clue: number[], cells: Uint8Array, n: number, out: Uint8Array): boolean {
  const K = clue.length;
  const S = K + 1;
  out.fill(0, 0, n);
  let j = 0;
  let pos = 0;
  while (j < K) {
    const b = clue[j];
    let totalW = 0;
    let nStarts = 0;
    for (let cand = pos; cand + b <= n; cand++) {
      if (filledPref[cand] - filledPref[pos] !== 0) continue;
      if (blocked[cand + b] - blocked[cand] !== 0) continue;
      let wgt = 0;
      if (j === K - 1) { if (clearTail[cand + b]) wgt = 1; }
      else if (cand + b < n && cells[cand + b] !== FILLED) wgt = bc[(cand + b + 1) * S + j + 1];
      if (wgt > 0) { startsBuf[nStarts] = cand; weightsBuf[nStarts] = wgt; nStarts++; totalW += wgt; }
    }
    if (nStarts === 0) return false;
    let pick = rand() * totalW;
    let chosen = startsBuf[nStarts - 1];
    for (let t = 0; t < nStarts; t++) {
      pick -= weightsBuf[t];
      if (pick < 0) { chosen = startsBuf[t]; break; }
    }
    for (let t = chosen; t < chosen + b; t++) out[t] = 1;
    pos = j === K - 1 ? chosen + b : chosen + b + 1;
    j++;
  }
  return true;
}

// Settle lines through a queue until the grid stops moving. `init` holds
// the line ids to start from (rows first, then columns); null means every
// line, which is what the first call on a fresh grid needs. Later calls
// only re-settle lines touched by the last branch, because the rest of
// the grid is already settled. Returns false on contradiction.
function propagate(g: Uint8Array, w: number, h: number, rows: number[][], cols: number[][], work: { steps: number }, init: Int32Array | null, initLen: number): boolean {
  queued.fill(0, 0, h + w);
  let head = 0;
  let tail = 0;
  if (init) {
    for (let k = 0; k < initLen; k++) {
      const id = init[k];
      if (!queued[id]) { queued[id] = 1; queue[tail++] = id; }
    }
  } else {
    for (let id = 0; id < h + w; id++) {
      queue[tail++] = id;
      queued[id] = 1;
    }
  }
  while (head < tail) {
    const id = queue[head++];
    queued[id] = 0;
    const isRow = id < h;
    const n = isRow ? w : h;
    const clue = isRow ? rows[id] : cols[id - h];
    if (isRow) {
      for (let i = 0; i < n; i++) stripCells[i] = g[id * w + i];
    } else {
      const x = id - h;
      for (let i = 0; i < n; i++) stripCells[i] = g[i * w + x];
    }
    work.steps++;
    const fixed = settleLine(clue, stripCells, n, stripFixed);
    if (fixed < 0) return false;
    for (let k = 0; k < fixed; k++) {
      const i = stripFixed[k];
      if (isRow) {
        g[id * w + i] = stripCells[i];
        const other = h + i;
        if (!queued[other]) { queued[other] = 1; queue[tail++] = other; }
      } else {
        g[i * w + (id - h)] = stripCells[i];
        if (!queued[i]) { queued[i] = 1; queue[tail++] = i; }
      }
    }
  }
  return true;
}

// Backtracking search over line placements. After settling to a fixed
// point, the line with the fewest fitting placements is branched on:
// when it has few, they are all tried in turn; when it has many, a
// uniform random sample of them is tried instead. Each branch fixes a
// whole line, and a wrong placement of a tightly constrained line is
// usually refuted by propagation at once, so the search stays shallow.
// `init` seeds the first propagation.
function search(g: Uint8Array, w: number, h: number, rows: number[][], cols: number[][], work: { steps: number; limit: number }, init: Int32Array | null, initLen: number): boolean {
  if (!propagate(g, w, h, rows, cols, work, init, initLen)) return false;
  let line = -1;
  let lineCount = 1 << 30;
  let lineUnk = 1 << 30;
  let lineRow = true;
  for (let y = 0; y < h; y++) {
    let unk = 0;
    for (let x = 0; x < w; x++) if (g[y * w + x] === UNKNOWN) unk++;
    if (unk === 0) continue;
    for (let i = 0; i < w; i++) stripCells[i] = g[y * w + i];
    analyze(rows[y], stripCells, w);
    work.steps++;
    const c = countPlacements(rows[y], stripCells, w, 100000);
    if (c < lineCount || (c === lineCount && unk < lineUnk)) { lineCount = c; lineUnk = unk; line = y; lineRow = true; }
  }
  for (let x = 0; x < w; x++) {
    let unk = 0;
    for (let y = 0; y < h; y++) if (g[y * w + x] === UNKNOWN) unk++;
    if (unk === 0) continue;
    for (let i = 0; i < h; i++) stripCells[i] = g[i * w + x];
    analyze(cols[x], stripCells, h);
    work.steps++;
    const c = countPlacements(cols[x], stripCells, h, 100000);
    if (c < lineCount || (c === lineCount && unk < lineUnk)) { lineCount = c; lineUnk = unk; line = x; lineRow = false; }
  }
  if (line < 0) return true;
  if (work.steps >= work.limit) return false;
  work.steps++;
  const n = lineRow ? w : h;
  const clue = lineRow ? rows[line] : cols[line];
  if (lineRow) {
    for (let i = 0; i < n; i++) stripCells[i] = g[line * w + i];
  } else {
    for (let i = 0; i < n; i++) stripCells[i] = g[i * w + line];
  }
  analyze(clue, stripCells, n);
  const total = lineCount;
  const cross = new Int32Array(n);
  if (lineRow) {
    for (let i = 0; i < n; i++) cross[i] = h + i;
  } else {
    for (let i = 0; i < n; i++) cross[i] = i;
  }
  const tryOne = (place: Uint8Array, base: number): boolean => {
    const next = g.slice();
    if (lineRow) {
      for (let i = 0; i < n; i++) next[line * w + i] = place[base + i] ? FILLED : EMPTY;
    } else {
      for (let i = 0; i < n; i++) next[i * w + line] = place[base + i] ? FILLED : EMPTY;
    }
    if (search(next, w, h, rows, cols, work, cross, n)) {
      g.set(next);
      return true;
    }
    return false;
  };
  if (total <= MAXP) {
    const found = genPlacements(clue, stripCells, n, MAXP);
    const snaps = placeBuf.slice(0, found * MAXN);
    for (let p = 0; p < found; p++) {
      if (tryOne(snaps, p * MAXN)) return true;
      if (work.steps >= work.limit) return false;
    }
    return false;
  }
  buildBackCounts(clue, stripCells, n);
  const drawn = new Uint8Array(SAMPLE_N * MAXN);
  const seen = new Set<string>();
  const one = new Uint8Array(MAXN);
  let d = 0;
  let tries = 0;
  while (d < SAMPLE_N && tries < SAMPLE_N * 8) {
    tries++;
    if (!drawPlacement(clue, stripCells, n, one)) break;
    const key = one.subarray(0, n).join('');
    if (seen.has(key)) continue;
    seen.add(key);
    drawn.set(one.subarray(0, n), d * MAXN);
    d++;
  }
  for (let p = 0; p < d; p++) {
    if (tryOne(drawn, p * MAXN)) return true;
    if (work.steps >= work.limit) return false;
  }
  return false;
}

function solveOne(p: ReturnType<typeof readPuzzle>, text: string, work: { steps: number; limit: number }): Uint8Array {
  seedRand(text);
  const g = new Uint8Array(p.w * p.h);
  search(g, p.w, p.h, p.rows, p.cols, work, null, 0);
  return g;
}

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
// One work budget for the whole set, counted in solver steps so two runs
// agree, plus a per-puzzle cap so a hard puzzle cannot starve the rest.
const TOTAL_LIMIT = 800000;
const PER_PUZZLE = 130000;
const work = { steps: 0, limit: TOTAL_LIMIT };
for (const id of readdirSync(IN).sort()) {
  const text = readFileSync(join(IN, id, 'puzzle.txt'), 'utf8');
  const p = readPuzzle(text);
  work.limit = Math.min(TOTAL_LIMIT, work.steps + PER_PUZZLE);
  const g = solveOne(p, text, work);
  work.limit = TOTAL_LIMIT;
  const lines: string[] = [];
  for (let y = 0; y < p.h; y++) {
    let s = '';
    for (let x = 0; x < p.w; x++) s += g[y * p.w + x] === FILLED ? '#' : '.';
    lines.push(s);
  }
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), lines.join('\n') + '\n');
}
