import assert from 'node:assert';
import { test, describe } from 'node:test';
import { safeNumber, safeToFixed } from '../src/utils/safeNumber.ts';

describe('ConfidenceMeter Utility & Clamping Tests (Priority 2)', () => {
  test('correctly clamps and formats percentages for low, medium, and high scores', () => {
    // 1. Low score (Authentic)
    const scoreLow = 0.125;
    const percentLow = Math.max(0, Math.min(100, safeNumber(scoreLow) * 100));
    assert.strictEqual(safeToFixed(percentLow, 1), '12.5');
    assert.strictEqual(percentLow < 30, true);

    // 2. Medium score (Ambiguous / Conflicting)
    const scoreMed = 0.487;
    const percentMed = Math.max(0, Math.min(100, safeNumber(scoreMed) * 100));
    assert.strictEqual(safeToFixed(percentMed, 1), '48.7');
    assert.strictEqual(percentMed >= 30 && percentMed < 60, true);

    // 3. High score (Manipulated / Deepfake)
    const scoreHigh = 0.942;
    const percentHigh = Math.max(0, Math.min(100, safeNumber(scoreHigh) * 100));
    assert.strictEqual(safeToFixed(percentHigh, 1), '94.2');
    assert.strictEqual(percentHigh >= 60, true);

    // 4. Clamping bounds (negative and >1)
    const scoreNegative = -0.5;
    const clampedNeg = Math.max(0, Math.min(100, safeNumber(scoreNegative) * 100));
    assert.strictEqual(clampedNeg, 0);

    const scoreOver = 1.5;
    const clampedOver = Math.max(0, Math.min(100, safeNumber(scoreOver) * 100));
    assert.strictEqual(clampedOver, 100);
  });
});
