import fs from 'node:fs';
import assert from 'node:assert';
import { mapVerdict } from '../src/utils/verdictMapper.ts';

// 1. Verify Deepfake Video Response
const dfRaw = JSON.parse(fs.readFileSync('../backend/evaluation/scratch/df_resp.json', 'utf8'));
const dfVerdict = mapVerdict(dfRaw);

console.log('--- Deepfake Video Frontend Verdict ---');
console.log('Tier:', dfVerdict.tier);
console.log('Headline:', dfVerdict.headline);
console.log('Color:', dfVerdict.color);
console.log('Icon:', dfVerdict.icon);
console.log('Localization Override Applied:', dfVerdict.localization_override_applied);
console.log('OOD Gated:', dfVerdict.is_ood_gated);
console.log('Fused Score:', dfVerdict.fused_score);

assert.strictEqual(dfVerdict.headline, 'Likely Manipulated');
assert.strictEqual(dfVerdict.tier, 'LIKELY MANIPULATED');
assert.strictEqual(dfVerdict.color, '#f43f5e');
assert.strictEqual(dfVerdict.localization_override_applied, true);
assert.ok(dfVerdict.fused_score >= 0.75);

// 2. Verify Real Video Response
const realRaw = JSON.parse(fs.readFileSync('../backend/evaluation/scratch/real_resp.json', 'utf8'));
const realVerdict = mapVerdict(realRaw);

console.log('\n--- Real Video Frontend Verdict ---');
console.log('Tier:', realVerdict.tier);
console.log('Headline:', realVerdict.headline);
console.log('Color:', realVerdict.color);
console.log('Icon:', realVerdict.icon);
console.log('Localization Override Applied:', realVerdict.localization_override_applied);
console.log('OOD Gated:', realVerdict.is_ood_gated);
console.log('Fused Score:', realVerdict.fused_score);

assert.strictEqual(realVerdict.headline, 'Likely Authentic');
assert.strictEqual(realVerdict.tier, 'LIKELY AUTHENTIC');
assert.strictEqual(realVerdict.localization_override_applied, false);
assert.strictEqual(realVerdict.is_ood_gated, false);

console.log('\n[FRONTEND VERIFICATION PASSED] Both Deepfake and Real video UX verdicts verified!');
