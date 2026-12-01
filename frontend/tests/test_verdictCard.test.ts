import assert from 'node:assert';
import { test, describe } from 'node:test';
import { mapVerdict } from '../src/utils/verdictMapper.ts';
import type { AnalysisResponse } from '../src/types/analysis.ts';

describe('VerdictCard Component Mapping & Rendering Tests (Priority 1)', () => {
  test('VerdictCard correctly structures INDETERMINATE into UNCERTAIN - MIXED SIGNALS card', () => {
    const indetResponse: Partial<AnalysisResponse> = {
      scannable: true,
      classification: 'INDETERMINATE',
      message: 'Models have conflicting evidence.',
      assessment: {
        agreement_state: 'CONFLICTING',
        final_assessment: 'INDETERMINATE',
      } as any,
    };

    const verdict = mapVerdict(indetResponse as AnalysisResponse);
    assert.strictEqual(verdict.tier, 'UNCERTAIN - MIXED SIGNALS');
    assert.strictEqual(verdict.headline, 'Inconclusive');
    assert.strictEqual(
      verdict.subtitle,
      'Inconclusive: The system detected conflicting signals. Manual review recommended.'
    );
    assert.strictEqual(verdict.user_action, 'Consult a specialist.');
    assert.strictEqual(verdict.confidence_label, 'Low');
  });

  test('VerdictCard correctly structures OOD Unknown Synthesis into Purple Gated Card', () => {
    const oodResponse: Partial<AnalysisResponse> = {
      scannable: true,
      classification: 'UNKNOWN_SYNTHESIS',
      ood_status: 'unknown_synthesis',
      assessment: {
        final_assessment: 'UNKNOWN_SYNTHESIS',
        ood_status: 'unknown_synthesis',
        confidence_level: 'LOW',
      } as any,
    };

    const verdict = mapVerdict(oodResponse as AnalysisResponse);
    assert.strictEqual(verdict.tier, 'UNKNOWN SYNTHESIS');
    assert.strictEqual(verdict.headline, 'Unknown Generative Model');
    assert.strictEqual(verdict.color, '#c084fc');
    assert.strictEqual(verdict.user_action, 'Consult a specialist.');
  });
});
