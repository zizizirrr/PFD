const assert = require('node:assert/strict');
const fs = require('node:fs');
const rows = require('./test2199.json');
const readme = fs.readFileSync(__dirname + '/README.md', 'utf8');
const names = ['ST++', 'U2PL', 'CorrMatch', 'UniMatch', 'UniMatch V2'];
const fields = ['BG_IoU','FG_IoU','mIoU','S_alpha','maxF_beta','E_phi_max','MAE'];
assert.equal(rows.length,10);
const tex = process.argv[2] && fs.readFileSync(process.argv[2],'utf8')
    .split('\\label{tab:orsi4199_quantitative}')[1].split('\\bottomrule')[0]
    .split('\n').filter(line => /& (Baseline|\+PFD) &/.test(line));
if (tex) assert.equal(tex.length,10);
rows.forEach((r,i) => {
    assert.equal(r.split,'Test2199');
    assert.equal(r.images,2199);
    assert.equal(r.framework,names[Math.floor(i/2)]);
    assert.equal(r.method,i%2 ? 'PFD_v6' : 'Baseline');
    if (i%2) {
        assert.equal(r.record,rows[i-1].record);
        assert.match(r.sha256,/^[0-9a-f]{64}$/);
    }
    const c = r.counts;
    const [b,f] = [0,1].map(k => Array.isArray(c) ?
        c[k][k]/(c[k][k]+c[0][1]+c[1][0]) : c.intersections[k]/c.unions[k]);
    [b,f,(b+f)/2].forEach((v,j) => assert.ok(Math.abs(v-r[fields[j]]) < 1e-10));
    const scores = fields.map((k,j) => j<3 ? (100*r[k]).toFixed(2) : r[k].toFixed(4));
    assert.ok(readme.includes('| '+[r.framework,r.method,...scores].join(' | ')+' |'));
    if (tex) assert.deepEqual(tex[i].match(/\d+\.\d+/g), scores);
});
console.log('Test2199 verified: 5 pairs, 70 scores, 10 pooled IoUs.');
