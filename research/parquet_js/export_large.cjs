const fs = require('fs');
const path = require('path');
const { pathToFileURL } = require('url');

function shuffle(values, rng) {
  for (let i = values.length - 1; i > 0; i -= 1) {
    const j = Math.floor(rng() * (i + 1));
    [values[i], values[j]] = [values[j], values[i]];
  }
  return values;
}

function mulberry32(seed) {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4294967296;
  };
}

(async () => {
  const hyparquet = await import(
    pathToFileURL(path.resolve('research/parquet_js/node_modules/hyparquet/src/node.js')).href
  );
  const file = await hyparquet.asyncBufferFromFile(
    'research/results/proofwriter_full_train1.parquet'
  );
  const rows = await hyparquet.parquetReadObjects({
    file,
    columns: ['id', 'theory', 'question', 'answer', 'QDep'],
  });
  const cells = new Map();
  for (const row of rows) {
    const depth = Number(row.QDep);
    if (depth > 5) continue;
    const key = `${row.answer}|${depth}`;
    if (!cells.has(key)) cells.set(key, new Map());
    cells.get(key).set(row.theory, row);
  }
  const perCell = 186;
  const rng = mulberry32(20261102);
  const selected = [];
  for (const [key, theories] of [...cells.entries()].sort()) {
    const candidates = shuffle([...theories.values()], rng).slice(0, perCell);
    selected.push(...candidates);
    console.log(key, 'available', theories.size, 'selected', candidates.length);
  }
  selected.sort((a, b) => a.id.localeCompare(b.id));
  const out = 'research/results/proofwriter_train_large.jsonl';
  fs.writeFileSync(
    out,
    selected
      .map((row) => JSON.stringify({
        id: row.id,
        theory: row.theory,
        question: row.question,
        answer: row.answer === 'Unknown' ? 'Uncertain' : row.answer,
        QDep: Number(row.QDep),
      }))
      .join('\n') + '\n',
    'utf8'
  );
  console.log('wrote', selected.length, out);
})().catch((error) => {
  console.error(error);
  process.exit(1);
});
