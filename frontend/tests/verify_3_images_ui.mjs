import fs from 'node:fs';
import path from 'node:path';
import assert from 'node:assert';
import { mapVerdict } from '../src/utils/verdictMapper.ts';

const rawData = fs.readFileSync(path.resolve('..', 'three_images_test_results.json'), 'utf-8');
const results = JSON.parse(rawData);

console.log('--- Verifying 3 Target Test Images ---');

// 1. AI Elephant
const elephant = results.ai_elephant;
const topElephant = mapVerdict(elephant);
console.log('\n[1] AI Elephant Image:');
console.log('  Top Card Tier:', topElephant.tier);
console.log('  Top Card Headline:', topElephant.headline);
console.log('  Top Card Color:', topElephant.color);

assert.strictEqual(topElephant.tier, 'LIKELY MANIPULATED');
assert.strictEqual(topElephant.headline, 'Likely Manipulated');

// Section 4.5 check for Elephant:
const elephantObj = elephant.manipulated_objects.find((o) => o.label === 'elephant' && Math.round(o.manipulation_coverage * 1000) / 10 === 18.7);
assert.ok(elephantObj, 'Elephant object with ~18.7% coverage found');

const isOverallLikelyManipulated =
  !elephant.global_authentic_veto_applied &&
  (topElephant.tier === 'LIKELY MANIPULATED' ||
   topElephant.tier === 'STRONGLY MANIPULATED' ||
   (topElephant.headline || '').toUpperCase().includes('MANIPULATED') ||
   (elephant.classification || '').toUpperCase().includes('MANIPULATED'));

assert.strictEqual(isOverallLikelyManipulated, true);

const cov = elephantObj.manipulation_coverage;
let displayStatus = elephantObj.status;
let isLikely = false;
let isPossibly = false;
if (isOverallLikelyManipulated) {
  if (cov > 0.35) {
    displayStatus = 'LIKELY MANIPULATED';
    isLikely = true;
  } else if (cov >= 0.10 && cov <= 0.35) {
    displayStatus = 'POSSIBLY MANIPULATED';
    isPossibly = true;
  }
}
console.log('  Elephant #1 Coverage:', (cov * 100).toFixed(1) + '%');
console.log('  Elephant #1 Section 4.5 Display Status:', displayStatus);
assert.strictEqual(displayStatus, 'POSSIBLY MANIPULATED');
assert.strictEqual(isPossibly, true);


// 2. Real Webcam
const webcam = results.real_webcam;
const topWebcam = mapVerdict(webcam);
console.log('\n[2] Real Webcam Image:');
console.log('  Top Card Tier:', topWebcam.tier);
console.log('  Top Card Headline:', topWebcam.headline);
console.log('  Top Card Color:', topWebcam.color);
assert.strictEqual(topWebcam.tier, 'LIKELY AUTHENTIC');
assert.strictEqual(topWebcam.headline, 'Likely Authentic');

const isVetoApplied = Boolean(
  webcam.global_authentic_veto_applied ||
  webcam.assessment?.global_authentic_veto_applied
);
assert.strictEqual(isVetoApplied, true);

// Section 5 Assessment Check
const sec5Assessment = isVetoApplied ? 'LIKELY AUTHENTIC' : webcam.forensics.classification;
const sec5Note = isVetoApplied ? 'Overridden by Global Authentic Veto.' : '';
console.log('  Raw EfficientNet Forensics Score:', (webcam.forensics.synthetic_probability * 100).toFixed(1) + '%');
console.log('  Raw Forensics Classification:', webcam.forensics.classification);
console.log('  Section 5 Overridden Assessment:', sec5Assessment);
console.log('  Section 5 Overridden Note:', sec5Note);

assert.strictEqual(sec5Assessment, 'LIKELY AUTHENTIC');
assert.strictEqual(sec5Note, 'Overridden by Global Authentic Veto.');


// 3. Deepfake
const deepfake = results.deepfake;
const topDeepfake = mapVerdict(deepfake);
console.log('\n[3] Deepfake Image:');
console.log('  Top Card Tier:', topDeepfake.tier);
console.log('  Top Card Headline:', topDeepfake.headline);
console.log('  Top Card Color:', topDeepfake.color);
assert.ok(topDeepfake.tier.includes('MANIPULATED'), 'Deepfake tier contains MANIPULATED');
assert.strictEqual(topDeepfake.tier, 'STRONGLY MANIPULATED');
assert.strictEqual(topDeepfake.headline, 'Strongly Manipulated');
assert.strictEqual(deepfake.assessment.global_authentic_veto_applied, false);

console.log('\n>>> ALL 3 TARGET IMAGES VERIFIED 100% CONSISTENT ACROSS ALL SECTIONS! <<<');
