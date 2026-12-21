const path = require('path');
const { pathToFileURL } = require('url');
(async () => {
  const hyp = await import(pathToFileURL(path.resolve('research/parquet_js/node_modules/hyparquet/src/node.js')).href);
  for (const f of ['research/results/proofwriter_full_train1.parquet','research/results/proofwriter_full_train0.parquet']) {
    const file = await hyp.asyncBufferFromFile(f);
    const metadata = await hyp.parquetMetadataAsync(file);
    const schema = hyp.parquetSchema(metadata);
    console.log(f, Number(metadata.num_rows), schema.children.map(e=>e.element.name));
  }
})().catch(e=>{console.error(e); process.exit(1)});

