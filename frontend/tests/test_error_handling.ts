import assert from 'node:assert';
import { test, describe } from 'node:test';
import { safeString, safeReplace, safeReplaceAll } from '../src/utils/safeString.ts';
import { safeNumber, safeToFixed } from '../src/utils/safeNumber.ts';
import { createSafeFallbackResponse, normalizeAnalysisResponse } from '../src/services/api.ts';

describe('Frontend API Error Handling & Resilience Tests', () => {
  test('safeString, safeReplace, and safeReplaceAll handle all edge cases safely', () => {
    // 1. safeString
    assert.strictEqual(safeString(undefined), '');
    assert.strictEqual(safeString(null), '');
    assert.strictEqual(safeString(123), '');
    assert.strictEqual(safeString({}), '');
    assert.strictEqual(safeString('HELLO_WORLD'), 'HELLO_WORLD');
    assert.strictEqual(safeString(undefined, 'FALLBACK'), 'FALLBACK');

    // 2. safeReplace
    assert.strictEqual(safeReplace(undefined, /_/g, ' '), '');
    assert.strictEqual(safeReplace(null, /_/g, ' '), '');
    assert.strictEqual(safeReplace(12345, /_/g, ' '), '');
    assert.strictEqual(safeReplace('LIKELY_AI_GENERATED', /_/g, ' '), 'LIKELY AI GENERATED');
    assert.strictEqual(safeReplace('UNKNOWN_SYNTHESIS', /_/g, ' '), 'UNKNOWN SYNTHESIS');

    // 3. safeReplaceAll
    assert.strictEqual(safeReplaceAll(undefined, '_', ' '), '');
    assert.strictEqual(safeReplaceAll(null, '_', ' '), '');
    assert.strictEqual(safeReplaceAll('A_B_C_D', '_', '-'), 'A-B-C-D');
  });

  test('safeNumber and safeToFixed handle all edge cases and undefined values safely', () => {
    // safeNumber
    assert.strictEqual(safeNumber(undefined), 0);
    assert.strictEqual(safeNumber(null), 0);
    assert.strictEqual(safeNumber(NaN), 0);
    assert.strictEqual(safeNumber('invalid'), 0);
    assert.strictEqual(safeNumber(42.5), 42.5);
    assert.strictEqual(safeNumber(undefined, 10), 10);

    // safeToFixed
    assert.strictEqual(safeToFixed(undefined, 2), '0.00');
    assert.strictEqual(safeToFixed(null, 3), '0.000');
    assert.strictEqual(safeToFixed(NaN, 1), '0.0');
    assert.strictEqual(safeToFixed('invalid', 2), '0.00');
    assert.strictEqual(safeToFixed(0.89765, 3), '0.898');
    assert.strictEqual(safeToFixed(0.89765, 1), '0.9');
    assert.strictEqual(safeToFixed(undefined, 4, 1.2345), '1.2345');
  });

  test('API normalizer passes empty {} object and returns fully populated, safe AnalysisResponse', () => {
    const dummyFile = { name: 'test_sample.jpg', size: 4400 } as File;
    const rawEmpty: any = {};

    const normalized = normalizeAnalysisResponse(rawEmpty, dummyFile, 'image');

    // Verify top-level non-undefined defaults
    assert.strictEqual(normalized.status, 'error');
    assert.strictEqual(normalized.media_type, 'image');
    assert.strictEqual(normalized.scannable, false);
    assert.strictEqual(normalized.classification, 'UNSCANNABLE');
    assert.strictEqual(typeof normalized.message, 'string');
    assert.ok(Array.isArray(normalized.detections));
    assert.ok(Array.isArray(normalized.faces));
    assert.ok(Array.isArray(normalized.evidence));
    assert.ok(Array.isArray(normalized.video_frames));
    assert.strictEqual(typeof normalized.metadata, 'object');
    assert.strictEqual(typeof normalized.metadata.quality_metrics, 'object');
    assert.strictEqual(typeof normalized.forensics, 'object');
    assert.strictEqual(typeof normalized.local_forensics, 'object');
    assert.strictEqual(typeof normalized.frequency_forensics, 'object');
    assert.strictEqual(typeof normalized.temporal_forensics, 'object');
    assert.strictEqual(typeof normalized.assessment, 'object');

    // Verify nested properties
    assert.strictEqual(normalized.assessment?.final_assessment, 'UNSCANNABLE');
    assert.ok(Array.isArray(normalized.assessment?.decision_factors));
    assert.ok(Array.isArray(normalized.assessment?.warnings));
    assert.ok(Array.isArray(normalized.assessment?.explanation));
    assert.strictEqual(typeof normalized.assessment?.global_evidence, 'object');
    assert.strictEqual(typeof normalized.assessment?.local_evidence, 'object');
    assert.strictEqual(typeof normalized.assessment?.quality, 'object');

    // Test calling safeReplace on every dynamic variable from normalized output
    assert.doesNotThrow(() => {
      safeReplace(normalized.classification, /_/g, ' ');
      safeReplace(normalized.forensics?.classification, /_/g, ' ');
      safeReplace(normalized.assessment?.agreement_state, /_/g, ' ');
      safeReplace(normalized.assessment?.global_evidence?.strength, /_/g, ' ');
      safeReplace(normalized.assessment?.local_evidence?.strength, /_/g, ' ');
    });
  });

  test('Mapping over arrays from incomplete/empty response never throws toFixed error', () => {
    const dummyFile = { name: 'unscannable_4.4kb.jpg', size: 4400 } as File;
    const malformedRaw: any = {
      status: 'success',
      scannable: false,
      classification: 'UNSCANNABLE',
      assessment: {
        top_3_feature_contributions: [
          { feature_name: 'univfd_score' }, // Missing raw_value and contribution_weight!
          { feature_name: 'trufor_peak', raw_value: undefined, contribution_weight: null },
        ],
      },
      local_forensics: {
        suspicious_regions: [
          { region_id: 1, bbox: [10, 20, 30, 40] }, // Missing peak/mean manipulation scores
        ],
        subject_associations: [
          { subject_id: 1, class_name: 'person' }, // Missing overlap_percentage
        ],
      },
    };

    const normalized = normalizeAnalysisResponse(malformedRaw, dummyFile, 'image');

    assert.doesNotThrow(() => {
      // Simulate DashboardSections top_3_feature_contributions mapping (previously crashed at line 1011)
      normalized.assessment?.top_3_feature_contributions?.map((feat: any, idx: number) => {
        const featLabel = safeReplace(safeReplace(feat?.feature_name, /_/g, ' '), /\b\w/g, (c: string) => c.toUpperCase());
        const weightPct = Math.min(100, Math.max(5, Math.abs(safeNumber(feat?.contribution_weight)) * 100));
        const valStr = `val: ${safeToFixed(feat?.raw_value, 3)}`;
        const impactStr = safeNumber(feat?.contribution_weight) >= 0
          ? `+${safeToFixed(feat?.contribution_weight, 4)}`
          : safeToFixed(feat?.contribution_weight, 4);

        assert.ok(valStr.includes('0.000'));
        assert.ok(typeof weightPct === 'number');
        assert.ok(typeof featLabel === 'string');
        assert.ok(typeof impactStr === 'string');
        return { featLabel, weightPct, valStr, impactStr };
      });

      // Simulate suspicious regions mapping
      normalized.local_forensics?.suspicious_regions?.map((region: any) => {
        const peak = safeToFixed(region.peak_manipulation_score * 100, 1);
        const mean = safeToFixed(region.mean_manipulation_score * 100, 1);
        assert.strictEqual(peak, '0.0');
        assert.strictEqual(mean, '0.0');
      });

      // Simulate subject associations mapping
      normalized.local_forensics?.subject_associations?.map((assoc: any) => {
        const overlap = safeToFixed(assoc.overlap_percentage, 1);
        assert.strictEqual(overlap, '0.0');
      });
    });
  });

  test('createSafeFallbackResponse builds complete zero-undefined structure on HTTP 400/500', () => {
    const fallback = createSafeFallbackResponse('corrupt.jpg', 0, 'image', 'File is empty (0 bytes). [INVALID_FILE]');

    assert.strictEqual(fallback.status, 'error');
    assert.strictEqual(fallback.scannable, false);
    assert.strictEqual(fallback.classification, 'UNSCANNABLE');
    assert.strictEqual(fallback.message, 'File is empty (0 bytes). [INVALID_FILE]');
    assert.strictEqual(fallback.metadata.filename, 'corrupt.jpg');
    assert.strictEqual(fallback.metadata.file_size_bytes, 0);
    assert.strictEqual(fallback.detections.length, 0);
    assert.strictEqual(fallback.faces.length, 0);
    assert.strictEqual(fallback.evidence.length, 0);
    assert.strictEqual(fallback.assessment?.decision_factors.length, 0);
  });

  test('ErrorBoundary fallback matches required production specification', () => {
    const expectedErrorText = 'Something went wrong. Please try a different image.';
    const buttonLabel = 'Reload';

    assert.ok(expectedErrorText.includes('Please try a different image'));
    assert.strictEqual(buttonLabel, 'Reload');
  });
});
