const assert = require('node:assert/strict');
const fs = require('node:fs');
const rows = require('./test2199.json');
const readme = fs.readFileSync(__dirname + '/README.md', 'utf8');
const names = ['ST++', 'U2PL', 'CorrMatch', 'UniMatch', 'UniMatch V2'];
const fields = ['BG_IoU','FG_IoU','mIoU','S_alpha','maxF_beta','E_phi_max','MAE'];
assert.equal(rows.length,5);
const tex = process.argv[2] && fs.readFileSync(process.argv[2],'utf8')
    .split('\\label{tab:orsi4199_quantitative}')[1].split('\\bottomrule')[0]
    .split('\n').filter(line => /& (\+PFD) &/.test(line));
if (tex) assert.equal(tex.length,5);
rows.forEach((r,i) => {
    assert.equal(r.split,'Test2199');
    assert.equal(r.images,2199);
    assert.equal(r.framework,names[i]);
    assert.equal(r.method,'PFD_v6');
    assert.match(r.sha256,/^[0-9a-f]{64}$/);
    const c = r.counts;
    const [b,f] = [0,1].map(k => Array.isArray(c) ?
        c[k][k]/(c[k][k]+c[0][1]+c[1][0]) : c.intersections[k]/c.unions[k]);
    [b,f,(b+f)/2].forEach((v,j) => assert.ok(Math.abs(v-r[fields[j]]) < 1e-10));
    const scores = fields.map((k,j) => j<3 ? (100*r[k]).toFixed(2) : r[k].toFixed(4));
    assert.ok(readme.includes('| '+[r.framework,r.method,...scores].join(' | ')+' |'));
    if (tex) assert.deepEqual(tex[i].match(/\d+\.\d+/g), scores);
});
console.log('Test2199 verified: 5 PFD rows, 35 scores, 5 pooled IoUs.');
