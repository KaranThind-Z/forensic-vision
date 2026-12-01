import assert from 'node:assert';
import { test, describe } from 'node:test';
import { mapVerdict } from '../src/utils/verdictMapper.ts';
import type { AnalysisResponse } from '../src/types/analysis.ts';

describe('Verdict Mapper (Priority 0 Tests)', () => {
  test('maps UNKNOWN_SYNTHESIS (OOD Gate) correctly', () => {
    const oodResponse: Partial<AnalysisResponse> = {
      scannable: true,
      classification: 'UNKNOWN_SYNTHESIS',
      ood_status: 'unknown_synthesis',
      assessment: {
        final_assessment: 'UNKNOWN_SYNTHESIS',
        confidence_level: 'LOW',
        ood_status: 'unknown_synthesis',
        ood_distance: 57.46,
      } as any,
    };

    const res = mapVerdict(oodResponse as AnalysisResponse);
    assert.strictEqual(res.tier, 'UNKNOWN SYNTHESIS');
    assert.strictEqual(res.headline, 'Unknown Generative Model');
    assert.strictEqual(res.confidence_label, 'Low');
    assert.strictEqual(res.user_action, 'Consult a specialist.');
    assert.strictEqual(res.color, '#c084fc');
    assert.strictEqual(res.tooltip, 'AI-generated image outside our training distribution. Authenticity cannot be verified.');
  });

  test('maps STRONGLY AUTHENTIC (score < 0.15 & strong agreement)', () => {
    const authResponse: Partial<AnalysisResponse> = {
      scannable: true,
      classification: 'LIKELY_AUTHENTIC',
      forensics: { synthetic_score: 0.08 } as any,
      assessment: {
        agreement_state: 'STRONG_AGREEMENT',
        final_assessment: 'LIKELY_AUTHENTIC',
      } as any,
    };

    const res = mapVerdict(authResponse as AnalysisResponse);
    assert.strictEqual(res.tier, 'STRONGLY AUTHENTIC');
    assert.strictEqual(res.headline, 'Strongly Authentic');
    assert.strictEqual(res.confidence_label, 'High');
    assert.strictEqual(res.user_action, 'Trust this image.');
    assert.strictEqual(res.color, '#10b981');
    assert.strictEqual(res.tooltip, 'No manipulation detected. Natural lighting, texture, and edges.');
  });

  test('maps LIKELY AUTHENTIC (score < 0.40)', () => {
    const authResponse: Partial<AnalysisResponse> = {
      scannable: true,
      classification: 'LIKELY_AUTHENTIC',
      forensics: { synthetic_score: 0.28 } as any,
      assessment: {
        agreement_state: 'MODERATE_AGREEMENT',
      } as any,
    };

    const res = mapVerdict(authResponse as AnalysisResponse);
    assert.strictEqual(res.tier, 'LIKELY AUTHENTIC');
    assert.strictEqual(res.headline, 'Likely Authentic');
    assert.strictEqual(res.confidence_label, 'Medium');
    assert.strictEqual(res.user_action, 'Trust this image.');
    assert.strictEqual(res.color, '#34d399');
    assert.strictEqual(res.tooltip, 'Most signs point to a real image.');
  });

  test('maps UNCERTAIN - MIXED SIGNALS (INDETERMINATE or conflicting agreement)', () => {
    const indetResponse: Partial<AnalysisResponse> = {
      scannable: true,
      classification: 'INDETERMINATE',
      assessment: {
        agreement_state: 'CONFLICTING',
        final_assessment: 'INDETERMINATE',
      } as any,
    };

    const res = mapVerdict(indetResponse as AnalysisResponse);
    assert.strictEqual(res.tier, 'UNCERTAIN - MIXED SIGNALS');
    assert.strictEqual(res.headline, 'Inconclusive');
    assert.strictEqual(res.confidence_label, 'Low');
    assert.strictEqual(res.user_action, 'Consult a specialist.');
    assert.strictEqual(res.color, '#f59e0b');
    assert.strictEqual(res.tooltip, 'Mixed evidence. Some detectors say real; others flagged suspicious patterns.');
  });

  test('Priority 0: maps LIKELY_MANIPULATED to Likely Manipulated even if agreement is CONFLICTING and score is 0.5030', () => {
    const conflictingManipResponse: Partial<AnalysisResponse> = {
      scannable: true,
      classification: 'LIKELY_MANIPULATED',
      forensics: { synthetic_probability: 0.503 } as any,
      assessment: {
        final_assessment: 'LIKELY_MANIPULATED',
        agreement_state: 'CONFLICTING',
        confidence_level: 'MEDIUM',
      } as any,
    };

    const res = mapVerdict(conflictingManipResponse as AnalysisResponse);
    assert.strictEqual(res.tier, 'LIKELY MANIPULATED');
    assert.strictEqual(res.headline, 'Likely Manipulated');
    assert.notStrictEqual(res.headline, 'Inconclusive');
  });

  test('maps OOD LIKELY_MANIPULATED to AI-Generated / Manipulated (Unknown Source)', () => {
    const oodManipResponse: Partial<AnalysisResponse> = {
      scannable: true,
      classification: 'LIKELY_MANIPULATED',
      ood_status: 'unknown_synthesis',
      forensics: { synthetic_probability: 0.69 } as any,
      assessment: {
        final_assessment: 'LIKELY_MANIPULATED',
        confidence_level: 'HIGH',
        ood_status: 'unknown_synthesis',
      } as any,
    };

    const res = mapVerdict(oodManipResponse as AnalysisResponse);
    assert.strictEqual(res.tier, 'LIKELY MANIPULATED');
    assert.strictEqual(res.headline, 'AI-Generated / Manipulated (Unknown Source)');
    assert.strictEqual(res.subtitle, 'This image contains strong forensic evidence of manipulation. The specific AI generator is unknown (out of distribution).');
    assert.strictEqual(res.confidence_label, 'High');
    assert.strictEqual(res.color, '#c084fc');
    assert.strictEqual(res.is_ood_gated, true);
  });

  test('maps LIKELY MANIPULATED (score > 0.60)', () => {
    const fakeResponse: Partial<AnalysisResponse> = {
      scannable: true,
      classification: 'LIKELY_MANIPULATED',
      forensics: { synthetic_score: 0.65 } as any,
      assessment: {
        final_assessment: 'LIKELY_MANIPULATED',
        confidence_level: 'MEDIUM',
      } as any,
    };

    const res = mapVerdict(fakeResponse as AnalysisResponse);
    assert.strictEqual(res.tier, 'LIKELY MANIPULATED');
    assert.strictEqual(res.headline, 'Likely Manipulated');
    assert.strictEqual(res.confidence_label, 'Medium');
    assert.strictEqual(res.user_action, 'Use with caution.');
    assert.strictEqual(res.color, '#f97316');
    assert.strictEqual(res.tooltip, 'Multiple detectors found manipulation.');
  });

  test('maps STRONGLY MANIPULATED (score > 0.85)', () => {
    const deepfakeResponse: Partial<AnalysisResponse> = {
      scannable: true,
      classification: 'LIKELY_MANIPULATED',
      forensics: { synthetic_score: 0.94 } as any,
      assessment: {
        final_assessment: 'LIKELY_MANIPULATED',
      } as any,
    };

    const res = mapVerdict(deepfakeResponse as AnalysisResponse);
    assert.strictEqual(res.tier, 'STRONGLY MANIPULATED');
    assert.strictEqual(res.headline, 'Strongly Manipulated');
    assert.strictEqual(res.confidence_label, 'High');
    assert.strictEqual(res.user_action, 'Use with caution.');
    assert.strictEqual(res.color, '#f43f5e');
    assert.strictEqual(res.tooltip, 'Clear manipulation detected.');
  });

  test('maps LOCALIZATION OVERRIDE correctly with high confidence and localized subtitle', () => {
    const locResponse: Partial<AnalysisResponse> = {
      scannable: true,
      classification: 'LIKELY_MANIPULATED',
      localization_override_applied: true,
      localization_override_details: 'Manipulation localized on Face #1 with 81.7% coverage.',
      assessment: {
        final_assessment: 'LIKELY_MANIPULATED',
        confidence_level: 'HIGH',
        localization_override_applied: true,
        localization_override_details: 'Manipulation localized on Face #1 with 81.7% coverage.',
      } as any,
    };

    const res = mapVerdict(locResponse as AnalysisResponse);
    assert.strictEqual(res.tier, 'LIKELY MANIPULATED');
    assert.strictEqual(res.headline, 'Likely Manipulated');
    assert.strictEqual(res.subtitle, 'Manipulation localized on Face #1 with 81.7% coverage.');
    assert.strictEqual(res.confidence_label, 'High');
    assert.strictEqual(res.user_action, 'Use with caution.');
    assert.strictEqual(res.color, '#f43f5e');
    assert.strictEqual(res.localization_override_applied, true);
    assert.strictEqual(res.is_global_overridden, true);
  });

  test('removes Likely Authentic if OOD flag is active, mapping to UNKNOWN SYNTHESIS', () => {
    const oodAuthResponse: Partial<AnalysisResponse> = {
      scannable: true,
      classification: 'LIKELY_AUTHENTIC',
      ood_status: 'unknown_synthesis',
      forensics: { synthetic_probability: 0.22 } as any,
      assessment: {
        final_assessment: 'LIKELY_AUTHENTIC',
        confidence_level: 'MEDIUM',
        ood_status: 'unknown_synthesis',
        ood_distance: 62.1,
      } as any,
    };

    const res = mapVerdict(oodAuthResponse as AnalysisResponse);
    assert.notStrictEqual(res.headline, 'Likely Authentic');
    assert.strictEqual(res.tier, 'UNKNOWN SYNTHESIS');
    assert.strictEqual(res.headline, 'Unknown Generative Model');
    assert.strictEqual(res.color, '#c084fc');
    assert.strictEqual(res.icon, 'purple-shield');
    assert.strictEqual(res.is_ood_gated, true);
  });

  test('enforces Likely Manipulated (Red) when localization_override_applied is true even if final_score < 0.5', () => {
    const lowScoreOverrideResponse: Partial<AnalysisResponse> = {
      scannable: true,
      classification: 'LIKELY_AUTHENTIC',
      localization_override_applied: true,
      localization_override_details: 'Manipulation localized on Face #1 with 78.5% coverage.',
      forensics: { synthetic_probability: 0.20 } as any,
      assessment: {
        final_assessment: 'LIKELY_AUTHENTIC',
        confidence_level: 'HIGH',
        localization_override_applied: true,
      } as any,
    };

    const res = mapVerdict(lowScoreOverrideResponse as AnalysisResponse);
    assert.strictEqual(res.tier, 'LIKELY MANIPULATED');
    assert.strictEqual(res.headline, 'Likely Manipulated');
    assert.strictEqual(res.color, '#f43f5e');
    assert.strictEqual(res.icon, 'shield-alert');
    assert.strictEqual(res.localization_override_applied, true);
    assert.ok(res.fused_score >= 0.75);
  });

  test('Priority 0: enforces Likely Authentic (Green) when global_authentic_veto_applied is true even if face coverage is 100%', () => {
    const vetoResponse: Partial<AnalysisResponse> = {
      scannable: true,
      classification: 'LIKELY_AUTHENTIC',
      global_authentic_veto_applied: true,
      global_authentic_veto_details: 'Global Authentic Veto applied: Global models confirm this is a real image, overriding a localized false alarm from TruFor.',
      localization_override_applied: false,
      manipulated_objects: [
        {
          label: 'Face (Subject #1)',
          manipulation_coverage: 1.0,
          status: 'LIKELY MANIPULATED',
        } as any,
      ],
      assessment: {
        final_assessment: 'LIKELY_AUTHENTIC',
        global_authentic_veto_applied: true,
        global_authentic_veto_details: 'Global Authentic Veto applied: Global models confirm this is a real image, overriding a localized false alarm from TruFor.',
        confidence_level: 'HIGH',
      } as any,
    };

    const res = mapVerdict(vetoResponse as AnalysisResponse);
    assert.strictEqual(res.tier, 'LIKELY AUTHENTIC');
    assert.strictEqual(res.headline, 'Likely Authentic');
    assert.strictEqual(res.color, '#34d399');
    assert.strictEqual(
      res.subtitle,
      'Global Authentic Veto applied: Global models confirm this is a real image, overriding a localized false alarm from TruFor.'
    );
    assert.strictEqual(res.localization_override_applied, false);
    assert.notStrictEqual(res.headline, 'Likely Manipulated');
  });

  test('handles null/undefined and unscannable gracefully', () => {
    const nullRes = mapVerdict(null);
    assert.strictEqual(nullRes.tier, 'UNCERTAIN - MIXED SIGNALS');

    const unscannableRes = mapVerdict({ scannable: false } as any);
    assert.strictEqual(unscannableRes.tier, 'UNCERTAIN - MIXED SIGNALS');
  });
});
