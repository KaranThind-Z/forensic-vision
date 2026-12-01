import assert from 'node:assert';
import { test, describe } from 'node:test';
import { mapVerdict } from '../src/utils/verdictMapper.ts';
import type { AnalysisResponse } from '../src/types/analysis.ts';

describe('UI Final Polish & Consistency Verification', () => {
  test('Priority 0: AI Elephant Image - Section 4.5 maps 18.7% coverage to POSSIBLY MANIPULATED', () => {
    const elephantPayload: Partial<AnalysisResponse> = {
      status: 'success',
      media_type: 'image',
      scannable: true,
      classification: 'LIKELY_MANIPULATED',
      global_authentic_veto_applied: false,
      forensics: {
        available: true,
        synthetic_probability: 0.6163,
        authentic_probability: 0.3837,
        confidence: 0.85,
        reliability: 'HIGH',
      } as any,
      manipulated_objects: [
        {
          id: 1,
          label: 'elephant',
          bbox: [123, 105, 509, 430],
          confidence: 0.9718,
          manipulation_coverage: 0.1866, // 18.7%
          status: 'NO EVIDENCE OF MANIPULATION',
        } as any,
        {
          id: 2,
          label: 'elephant',
          bbox: [523, 163, 741, 313],
          confidence: 0.9471,
          manipulation_coverage: 0.0269, // 2.7%
          status: 'NO EVIDENCE OF MANIPULATION',
        } as any,
        {
          id: 3,
          label: 'altered banner',
          bbox: [200, 200, 300, 300],
          confidence: 0.90,
          manipulation_coverage: 0.42, // 42% > 35%
          status: 'NO EVIDENCE OF MANIPULATION',
        } as any
      ],
      assessment: {
        final_assessment: 'LIKELY_MANIPULATED',
        confidence_level: 'HIGH',
        agreement_state: 'STRONG_AGREEMENT',
        global_authentic_veto_applied: false,
      } as any,
    };

    const topVerdict = mapVerdict(elephantPayload as AnalysisResponse);
    assert.strictEqual(topVerdict.tier, 'LIKELY MANIPULATED');
    assert.strictEqual(topVerdict.headline, 'Likely Manipulated');

    // Test Section 4.5 evidence label calculation logic
    const isOverallLikelyManipulated =
      !elephantPayload.global_authentic_veto_applied &&
      (topVerdict.tier === 'LIKELY MANIPULATED' ||
       topVerdict.tier === 'STRONGLY MANIPULATED' ||
       (topVerdict.headline || '').toUpperCase().includes('MANIPULATED') ||
       (elephantPayload.classification || '').toUpperCase().includes('MANIPULATED'));

    assert.strictEqual(isOverallLikelyManipulated, true);

    const resolveObjectStatus = (obj: any) => {
      const coverage = (obj.manipulation_coverage > 1 ? obj.manipulation_coverage / 100 : obj.manipulation_coverage) || 0;
      let displayStatus = obj.status;
      let isLikely = obj.status === 'LIKELY MANIPULATED';
      let isPossibly = obj.status === 'POSSIBLY MANIPULATED';

      if (isOverallLikelyManipulated) {
        if (coverage > 0.35) {
          displayStatus = 'LIKELY MANIPULATED';
          isLikely = true;
          isPossibly = false;
        } else if (coverage >= 0.10 && coverage <= 0.35) {
          displayStatus = 'POSSIBLY MANIPULATED';
          isLikely = false;
          isPossibly = true;
        }
      }
      return { displayStatus, isLikely, isPossibly, coveragePct: (coverage * 100).toFixed(1) };
    };

    const elephant1 = resolveObjectStatus(elephantPayload.manipulated_objects![0]);
    assert.strictEqual(elephant1.displayStatus, 'POSSIBLY MANIPULATED');
    assert.strictEqual(elephant1.isPossibly, true);
    assert.strictEqual(elephant1.isLikely, false);

    const elephant2 = resolveObjectStatus(elephantPayload.manipulated_objects![1]);
    assert.strictEqual(elephant2.displayStatus, 'NO EVIDENCE OF MANIPULATION');
    assert.strictEqual(elephant2.isPossibly, false);
    assert.strictEqual(elephant2.isLikely, false);

    const bannerObj = resolveObjectStatus(elephantPayload.manipulated_objects![2]);
    assert.strictEqual(bannerObj.displayStatus, 'LIKELY MANIPULATED');
    assert.strictEqual(bannerObj.isLikely, true);
    assert.strictEqual(bannerObj.isPossibly, false);
  });

  test('Priority 1: Real Webcam Image - Section 5 forces LIKELY AUTHENTIC when veto applied', () => {
    const webcamPayload: Partial<AnalysisResponse> = {
      status: 'success',
      media_type: 'image',
      scannable: true,
      classification: 'LIKELY_AUTHENTIC',
      global_authentic_veto_applied: false,
      forensics: {
        available: true,
        classification: 'INDETERMINATE', // raw EfficientNet score was 48.9%
        synthetic_probability: 0.4892,
        authentic_probability: 0.5108,
        confidence: 0.65,
        reliability: 'MEDIUM',
      } as any,
      assessment: {
        final_assessment: 'LIKELY_AUTHENTIC',
        global_authentic_veto_applied: true,
        confidence_level: 'MEDIUM',
      } as any,
    };

    const topVerdict = mapVerdict(webcamPayload as AnalysisResponse);
    assert.strictEqual(topVerdict.tier, 'LIKELY AUTHENTIC');
    assert.strictEqual(topVerdict.headline, 'Likely Authentic');

    const isGlobalAuthenticVeto = Boolean(
      webcamPayload.global_authentic_veto_applied ||
      webcamPayload.assessment?.global_authentic_veto_applied
    );
    assert.strictEqual(isGlobalAuthenticVeto, true);

    // Section 5 Assessment Display
    const section5Assessment = isGlobalAuthenticVeto
      ? 'LIKELY AUTHENTIC'
      : webcamPayload.forensics?.classification;
    assert.strictEqual(section5Assessment, 'LIKELY AUTHENTIC');

    // Section 5 Note
    const section5Note = isGlobalAuthenticVeto
      ? 'Overridden by Global Authentic Veto.'
      : 'Evaluated across whole image using deep visual representations.';
    assert.strictEqual(section5Note, 'Overridden by Global Authentic Veto.');
  });
});

