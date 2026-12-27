// node --test scripts/test_reading_sync.cjs
const test = require('node:test');
const assert = require('node:assert/strict');
const {mapPosition} = require('../apps/web/reading-sync.js');

test('段落高度不一致时按段内进度双向定位', () => {
  const pairs = [[-8, -8], [100, 300], [300, 380], [560, 900]];
  const reverse = pairs.map(([a,b]) => [b,a]);
  assert.equal(mapPosition(200, 500, 800, pairs), 340);
  for (let y = 0; y <= 500; y++) {
    const z = mapPosition(y, 500, 800, pairs);
    assert.ok(Math.abs(mapPosition(z, 800, 500, reverse) - y) < 1e-6);
  }
});
test('空译文、无滚动空间及起止边界', () => {
  assert.equal(mapPosition(5, 10, 20, []), 10);
  assert.equal(mapPosition(10, 10, 0, []), 0);
  assert.equal(mapPosition(0, 0, 100, []), 0);
  assert.equal(mapPosition(-10, 100, 200, []), 0);
  assert.equal(mapPosition(110, 100, 200, []), 200);
});
