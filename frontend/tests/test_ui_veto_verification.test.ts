import assert from 'node:assert';
import { test, describe } from 'node:test';
import { mapVerdict } from '../src/utils/verdictMapper.ts';
import type { AnalysisResponse } from '../src/types/analysis.ts';

describe('UI Veto Verification (Priority 3 Tests)', () => {
  test('News Anchor Video: Top Card must be Green "Likely Authentic" when Global Authentic Veto is applied', () => {
    // Simulates the authentic news broadcast video where TruFor had high face coverage
    // but the backend correctly fired Global Authentic Veto.
    const newsAnchorPayload: Partial<AnalysisResponse> = {
      status: 'success',
      media_type: 'video',
      scannable: true,
      classification: 'LIKELY_AUTHENTIC',
      global_authentic_veto_applied: true,
      global_authentic_veto_details:
        'Global Authentic Veto applied: Global models confirm this is a real image, overriding a localized false alarm from TruFor.',
      localization_override_applied: false,
      forensics: {
        available: true,
        synthetic_probability: 0.724, // Studio broadcast compression artifact
        authentic_probability: 0.276,
        confidence: 0.85,
        reliability: 'HIGH',
      } as any,
      manipulated_objects: [
        {
          label: 'Face (Subject #1)',
          bbox: [100, 100, 200, 200],
          manipulation_coverage: 1.0, // 100% TruFor false alarm
          status: 'LIKELY MANIPULATED',
        } as any,
      ],
      assessment: {
        final_assessment: 'LIKELY_AUTHENTIC',
        confidence_level: 'HIGH',
        agreement_state: 'PARTIAL_AGREEMENT',
        global_authentic_veto_applied: true,
        global_authentic_veto_details:
          'Global Authentic Veto applied: Global models confirm this is a real image, overriding a localized false alarm from TruFor.',
        localization_override_applied: false,
      } as any,
    };

    const res = mapVerdict(newsAnchorPayload as AnalysisResponse);

    // 1. Top Card must be "Likely Authentic"
    assert.strictEqual(res.headline, 'Likely Authentic');
    assert.strictEqual(res.tier, 'LIKELY AUTHENTIC');

    // 2. Top Card must be Green
    assert.strictEqual(res.color, '#34d399');

    // 3. Subtitle must explain the Global Authentic Veto
    assert.strictEqual(
      res.subtitle,
      'Global Authentic Veto applied: Global models confirm this is a real image, overriding a localized false alarm from TruFor.'
    );

    // 4. Localization override MUST be false
    assert.strictEqual(res.localization_override_applied, false);

    // 5. Must NOT say Inconclusive or Likely Manipulated
    assert.notStrictEqual(res.headline, 'Likely Manipulated');
    assert.notStrictEqual(res.headline, 'Inconclusive');
  });

  test('Deepfake Video: Top Card must be Red "Likely Manipulated" (veto should NOT fire)', () => {
    // Simulates a genuine deepfake video where manipulation is real.
    // The veto must NOT fire, and the final verdict must be Manipulated.
    const deepfakePayload: Partial<AnalysisResponse> = {
      status: 'success',
      media_type: 'video',
      scannable: true,
      classification: 'LIKELY_MANIPULATED',
      global_authentic_veto_applied: false,
      localization_override_applied: true,
      forensics: {
        available: true,
        synthetic_probability: 0.88,
        authentic_probability: 0.12,
        confidence: 0.90,
        reliability: 'HIGH',
      } as any,
      manipulated_objects: [
        {
          label: 'Face (Subject #1)',
          bbox: [120, 110, 230, 220],
          manipulation_coverage: 0.85,
          status: 'LIKELY MANIPULATED',
        } as any,
      ],
      assessment: {
        final_assessment: 'LIKELY_MANIPULATED',
        confidence_level: 'HIGH',
        agreement_state: 'STRONG_AGREEMENT',
        global_authentic_veto_applied: false,
        localization_override_applied: true,
      } as any,
    };

    const res = mapVerdict(deepfakePayload as AnalysisResponse);

    // 1. Top Card must be "Likely Manipulated"
    assert.strictEqual(res.headline, 'Likely Manipulated');

    // 2. Color must be Red / Rose danger color
    assert.strictEqual(res.color, '#f43f5e');

    // 3. Localization override MUST be true
    assert.strictEqual(res.localization_override_applied, true);

    // 4. Must NOT be marked as authentic
    assert.notStrictEqual(res.tier, 'LIKELY AUTHENTIC');
    assert.notStrictEqual(res.headline, 'Likely Authentic');
  });

  test('Deepfake with score 0.5030 and conflicting agreement: Top Card must be "Likely Manipulated"', () => {
    const borderlineDeepfake: Partial<AnalysisResponse> = {
      status: 'success',
      media_type: 'image',
      scannable: true,
      classification: 'LIKELY_MANIPULATED',
      global_authentic_veto_applied: false,
      forensics: {
        available: true,
        synthetic_probability: 0.503,
      } as any,
      assessment: {
        final_assessment: 'LIKELY_MANIPULATED',
        confidence_level: 'MEDIUM',
        agreement_state: 'CONFLICTING',
        global_authentic_veto_applied: false,
      } as any,
    };

    const res = mapVerdict(borderlineDeepfake as AnalysisResponse);

    assert.strictEqual(res.headline, 'Likely Manipulated');
    assert.strictEqual(res.tier, 'LIKELY MANIPULATED');
    assert.notStrictEqual(res.headline, 'Inconclusive');
  });

  test('Veto takes precedence even when backend provides custom technical details or localization override flag is true', () => {
    const payload: Partial<AnalysisResponse> = {
      status: 'success',
      scannable: true,
      localization_override_applied: true,
      assessment: {
        global_authentic_veto_applied: true,
        global_authentic_veto_details: 'Raw internal debug message',
        localization_override_applied: true,
      } as any,
    };

    const res = mapVerdict(payload as AnalysisResponse);
    assert.strictEqual(res.tier, 'LIKELY AUTHENTIC');
    assert.strictEqual(res.headline, 'Likely Authentic');
    assert.strictEqual(res.color, '#34d399');
    assert.strictEqual(
      res.subtitle,
      'Global Authentic Veto applied: Global models confirm this is a real image, overriding a localized false alarm from TruFor.'
    );
    assert.strictEqual(res.localization_override_applied, false);
  });
});
