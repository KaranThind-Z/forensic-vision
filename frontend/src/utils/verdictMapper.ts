import type { AnalysisResponse } from '../types/analysis.ts';
import { safeNumber } from './safeNumber.ts';

export type VerdictTier =
  | 'STRONGLY AUTHENTIC'
  | 'LIKELY AUTHENTIC'
  | 'UNCERTAIN - MIXED SIGNALS'
  | 'LIKELY MANIPULATED'
  | 'STRONGLY MANIPULATED'
  | 'UNKNOWN SYNTHESIS';

export type ConfidenceLabel = 'High' | 'Medium' | 'Low';
export type UserAction = 'Trust this image.' | 'Use with caution.' | 'Consult a specialist.';

export interface VerdictDetails {
  tier: VerdictTier;
  headline: string;
  subtitle: string;
  color: string;
  bgColor: string;
  borderColor: string;
  icon: 'shield-check' | 'check-circle' | 'help-circle' | 'alert-triangle' | 'shield-alert' | 'purple-shield';
  confidence_label: ConfidenceLabel;
  user_action: UserAction;
  tooltip: string;
  fused_score: number;
  localization_override_applied: boolean;
  localization_override_details?: string;
  is_ood_gated: boolean;
  is_global_overridden: boolean;
}

/**
 * Maps raw backend forensic analysis responses into non-technical, 5-tier product UX verdicts.
 */
export function mapVerdict(analysis: AnalysisResponse | null | undefined): VerdictDetails {
  if (!analysis || !analysis.scannable) {
    return {
      tier: 'UNCERTAIN - MIXED SIGNALS',
      headline: 'Inconclusive',
      subtitle: 'Inconclusive: The system detected conflicting signals. Manual review recommended.',
      color: '#f59e0b',
      bgColor: 'rgba(245, 158, 11, 0.12)',
      borderColor: 'rgba(245, 158, 11, 0.4)',
      icon: 'shield-alert',
      confidence_label: 'Low',
      user_action: 'Consult a specialist.',
      tooltip: 'Mixed evidence. Some detectors say real; others flagged suspicious patterns.',
      fused_score: 0.5,
      localization_override_applied: false,
      is_ood_gated: false,
      is_global_overridden: false,
    };
  }

  // 0. Check Global Authentic Veto first
  const isGlobalAuthenticVeto = Boolean(
    analysis.global_authentic_veto_applied === true ||
    analysis.assessment?.global_authentic_veto_applied === true ||
    (analysis as any)?.assessment_report?.global_authentic_veto_applied === true ||
    analysis.global_authentic_veto_applied ||
    analysis.assessment?.global_authentic_veto_applied ||
    (analysis as any)?.assessment_report?.global_authentic_veto_applied
  );

  if (isGlobalAuthenticVeto) {
    const rawScore = analysis.forensics?.synthetic_probability ?? analysis.assessment?.global_evidence?.synthetic_score ?? 0.15;
    const vetoSubtitle = 'Global Authentic Veto applied: Global models confirm this is a real image, overriding a localized false alarm from TruFor.';

    return {
      tier: 'LIKELY AUTHENTIC',
      headline: 'Likely Authentic',
      subtitle: vetoSubtitle,
      color: '#34d399',
      bgColor: 'rgba(52, 211, 153, 0.14)',
      borderColor: 'rgba(52, 211, 153, 0.45)',
      icon: 'check-circle',
      confidence_label: (analysis.assessment?.confidence_level === 'MEDIUM' ? 'Medium' : (analysis.assessment?.confidence_level === 'LOW' ? 'Low' : 'High')),
      user_action: 'Trust this image.',
      tooltip: analysis.assessment?.global_authentic_veto_details || analysis.global_authentic_veto_details || vetoSubtitle,
      fused_score: Math.min(Number(rawScore) || 0.15, 0.25),
      localization_override_applied: false,
      is_ood_gated: false,
      is_global_overridden: false,
    };
  }

  // 1. Check Localization-Backed Verdict Override
  const isLocOverride = !isGlobalAuthenticVeto && Boolean(
    analysis.localization_override_applied ||
    analysis.assessment?.localization_override_applied ||
    (analysis.manipulated_objects && analysis.manipulated_objects.some((obj: any) => (obj.manipulation_coverage ?? 0) > 0.70 || ((obj.attributes as any)?.max_coverage ?? 0) > 0.70)) ||
    ((analysis.assessment as any)?.manipulated_objects && (analysis.assessment as any).manipulated_objects.some((obj: any) => (obj.manipulation_coverage ?? 0) > 0.70 || ((obj.attributes as any)?.max_coverage ?? 0) > 0.70))
  );

  const locDetails =
    analysis.localization_override_details ||
    analysis.assessment?.localization_override_details ||
    'Manipulation localized on detected subject/object.';

  // 2. Check Out-Of-Distribution (OOD) unknown synthesis gate
  const isOod = Boolean(
    analysis.ood_status === 'unknown_synthesis' ||
    analysis.assessment?.ood_status === 'unknown_synthesis' ||
    analysis.classification === 'UNKNOWN_SYNTHESIS' ||
    analysis.assessment?.final_assessment === 'UNKNOWN_SYNTHESIS' ||
    analysis.ood_override_applied ||
    analysis.assessment?.ood_override_applied
  );

  const isGlobalOverridden = isLocOverride;

  // Priority 1: If localization_override_applied is true, the main text MUST say "Likely Manipulated" (Red), regardless of final_score
  if (isLocOverride) {
    const rawScore = analysis.forensics?.synthetic_probability ?? analysis.assessment?.global_evidence?.synthetic_score ?? 0.85;
    return {
      tier: 'LIKELY MANIPULATED',
      headline: 'Likely Manipulated',
      subtitle: locDetails,
      color: '#f43f5e',
      bgColor: 'rgba(244, 63, 94, 0.14)',
      borderColor: 'rgba(244, 63, 94, 0.45)',
      icon: 'shield-alert',
      confidence_label: (analysis.assessment?.confidence_level === 'MEDIUM' ? 'Medium' : 'High'),
      user_action: 'Use with caution.',
      tooltip: 'High manipulation coverage localized on detected object.',
      fused_score: Math.max(Number(rawScore) || 0, 0.75),
      localization_override_applied: true,
      localization_override_details: locDetails,
      is_ood_gated: isOod,
      is_global_overridden: true,
    };
  }

  // 1. Extract score and agreement metrics
  const agreement = (analysis.assessment?.agreement_state || '').toUpperCase();
  const classification = (analysis.classification || '').toUpperCase();
  const finalAssessment = (analysis.assessment?.final_assessment || '').toUpperCase();

  // Fused synthetic probability score (0.0 to 1.0)
  let fusedScore = 0.5;
  if (analysis.forensics?.synthetic_probability !== undefined && analysis.forensics?.synthetic_probability !== null) {
    fusedScore = safeNumber(analysis.forensics.synthetic_probability, 0.5);
  } else if ((analysis.forensics as any)?.synthetic_score !== undefined && (analysis.forensics as any)?.synthetic_score !== null) {
    fusedScore = safeNumber((analysis.forensics as any).synthetic_score, 0.5);
  } else if (analysis.assessment?.global_evidence?.synthetic_score !== undefined && analysis.assessment?.global_evidence?.synthetic_score !== null) {
    fusedScore = safeNumber(analysis.assessment.global_evidence.synthetic_score, 0.5);
  } else if (analysis.local_forensics?.forgery_detection_score !== undefined && analysis.local_forensics?.forgery_detection_score !== null) {
    fusedScore = safeNumber(analysis.local_forensics.forgery_detection_score, 0.5);
  } else if (classification === 'LIKELY_AUTHENTIC' || finalAssessment === 'LIKELY_AUTHENTIC') {
    fusedScore = 0.10;
  } else if (classification === 'LIKELY_MANIPULATED' || classification === 'LIKELY_AI_GENERATED' || finalAssessment === 'LIKELY_MANIPULATED') {
    fusedScore = 0.75;
  }

  // Priority 1: Remove "Likely Authentic" text if any red flags (OOD or Localized) are active.
  if (isOod) {
    const isManipulated =
      analysis.classification === 'LIKELY_MANIPULATED' ||
      analysis.assessment?.final_assessment === 'LIKELY_MANIPULATED' ||
      analysis.classification === 'LIKELY_AI_GENERATED' ||
      analysis.assessment?.final_assessment === 'LIKELY_AI_GENERATED' ||
      fusedScore > 0.50;

    if (isManipulated) {
      return {
        tier: 'LIKELY MANIPULATED',
        headline: 'AI-Generated / Manipulated (Unknown Source)',
        subtitle: 'This image contains strong forensic evidence of manipulation. The specific AI generator is unknown (out of distribution).',
        color: '#c084fc',
        bgColor: 'rgba(192, 132, 252, 0.15)',
        borderColor: 'rgba(192, 132, 252, 0.5)',
        icon: 'purple-shield',
        confidence_label: 'High',
        user_action: 'Use with caution.',
        tooltip: 'This image contains strong forensic evidence of manipulation. The specific AI generator is unknown (out of distribution).',
        fused_score: analysis.forensics?.synthetic_probability ?? (analysis.assessment as any)?.fused_score ?? 0.69,
        localization_override_applied: false,
        localization_override_details: locDetails,
        is_ood_gated: true,
        is_global_overridden: isGlobalOverridden,
      };
    }

    return {
      tier: 'UNKNOWN SYNTHESIS',
      headline: 'Unknown Generative Model',
      subtitle: 'This image is outside the model\'s training distribution. The AI generator is unknown.',
      color: '#c084fc',
      bgColor: 'rgba(192, 132, 252, 0.15)',
      borderColor: 'rgba(192, 132, 252, 0.5)',
      icon: 'purple-shield',
      confidence_label: 'Low',
      user_action: 'Consult a specialist.',
      tooltip: 'AI-generated image outside our training distribution. Authenticity cannot be verified.',
      fused_score: fusedScore,
      localization_override_applied: false,
      is_ood_gated: true,
      is_global_overridden: false,
    };
  }

  // 2. Resolve unified confidence label from backend assessment if available, otherwise derived from recalibrated tiers
  let resolvedConfidence: ConfidenceLabel = 'Medium';
  const backendConf = analysis.assessment?.confidence_level;
  if (backendConf === 'HIGH') {
    resolvedConfidence = 'High';
  } else if (backendConf === 'LOW') {
    resolvedConfidence = 'Low';
  } else if (backendConf === 'MEDIUM') {
    resolvedConfidence = 'Medium';
  } else {
    // Recalibrated confidence tier thresholds:
    // HIGH: fused_score <= 0.10 or >= 0.70
    // MEDIUM: 0.10 < fused_score < 0.30 or 0.50 < fused_score < 0.70
    // LOW: 0.30 <= fused_score <= 0.50
    if (fusedScore <= 0.10 || fusedScore >= 0.70) {
      resolvedConfidence = 'High';
    } else if (fusedScore >= 0.30 && fusedScore <= 0.50) {
      resolvedConfidence = 'Low';
    } else {
      resolvedConfidence = 'Medium';
    }
  }

  const finalVerdict = (
    (analysis as any)?.final_verdict ||
    (analysis.assessment as any)?.final_verdict ||
    analysis.classification ||
    analysis.assessment?.final_assessment ||
    ''
  ).toUpperCase();

  // Tier: UNCERTAIN - MIXED SIGNALS
  // The "Inconclusive" yellow banner should ONLY be used if the backend explicitly returns INDETERMINATE.
  if (
    classification === 'INDETERMINATE' ||
    finalAssessment === 'INDETERMINATE' ||
    finalVerdict === 'INDETERMINATE'
  ) {
    return {
      tier: 'UNCERTAIN - MIXED SIGNALS',
      headline: 'Inconclusive',
      subtitle: 'Inconclusive: The system detected conflicting signals. Manual review recommended.',
      color: '#f59e0b',
      bgColor: 'rgba(245, 158, 11, 0.12)',
      borderColor: 'rgba(245, 158, 11, 0.4)',
      icon: 'shield-alert',
      confidence_label: resolvedConfidence === 'High' ? 'Medium' : resolvedConfidence,
      user_action: 'Consult a specialist.',
      tooltip: 'Mixed evidence. Some detectors say real; others flagged suspicious patterns.',
      fused_score: fusedScore,
      localization_override_applied: false,
      is_ood_gated: false,
      is_global_overridden: isGlobalOverridden,
    };
  }

  // Tier: STRONGLY MANIPULATED
  if (fusedScore > 0.85) {
    return {
      tier: 'STRONGLY MANIPULATED',
      headline: 'Strongly Manipulated',
      subtitle: 'Clear manipulation detected across multiple forensic backbones.',
      color: '#f43f5e',
      bgColor: 'rgba(244, 63, 94, 0.14)',
      borderColor: 'rgba(244, 63, 94, 0.45)',
      icon: 'shield-alert',
      confidence_label: resolvedConfidence,
      user_action: resolvedConfidence === 'Low' ? 'Consult a specialist.' : 'Use with caution.',
      tooltip: 'Clear manipulation detected.',
      fused_score: fusedScore,
      localization_override_applied: false,
      is_ood_gated: false,
      is_global_overridden: isGlobalOverridden,
    };
  }

  // Tier: LIKELY MANIPULATED
  if (
    fusedScore > 0.60 ||
    classification === 'LIKELY_MANIPULATED' ||
    classification === 'LIKELY_AI_GENERATED' ||
    finalAssessment === 'LIKELY_MANIPULATED' ||
    finalAssessment === 'LIKELY_AI_GENERATED' ||
    finalVerdict === 'LIKELY_MANIPULATED' ||
    finalVerdict === 'LIKELY_AI_GENERATED'
  ) {
    return {
      tier: 'LIKELY MANIPULATED',
      headline: 'Likely Manipulated',
      subtitle: 'Multiple detectors found signs of manipulation or generative synthesis.',
      color: '#f97316',
      bgColor: 'rgba(249, 115, 22, 0.14)',
      borderColor: 'rgba(249, 115, 22, 0.45)',
      icon: 'alert-triangle',
      confidence_label: resolvedConfidence,
      user_action: resolvedConfidence === 'Low' ? 'Consult a specialist.' : 'Use with caution.',
      tooltip: 'Multiple detectors found manipulation.',
      fused_score: fusedScore,
      localization_override_applied: false,
      is_ood_gated: false,
      is_global_overridden: isGlobalOverridden,
    };
  }

  // Tier: STRONGLY AUTHENTIC
  if (
    fusedScore < 0.15 &&
    (agreement === 'STRONG_AGREEMENT' || agreement === 'MODERATE_AGREEMENT' || agreement === '')
  ) {
    return {
      tier: 'STRONGLY AUTHENTIC',
      headline: 'Strongly Authentic',
      subtitle: 'No manipulation detected. Natural lighting, texture, and edges.',
      color: '#10b981',
      bgColor: 'rgba(16, 185, 129, 0.14)',
      borderColor: 'rgba(16, 185, 129, 0.45)',
      icon: 'shield-check',
      confidence_label: resolvedConfidence,
      user_action: resolvedConfidence === 'Low' ? 'Consult a specialist.' : 'Trust this image.',
      tooltip: 'No manipulation detected. Natural lighting, texture, and edges.',
      fused_score: fusedScore,
      localization_override_applied: false,
      is_ood_gated: false,
      is_global_overridden: false,
    };
  }

  // Tier: LIKELY AUTHENTIC (fused_score < 0.40)
  return {
    tier: 'LIKELY AUTHENTIC',
    headline: 'Likely Authentic',
    subtitle: 'Most signs point to a real image with no significant tampering signatures.',
    color: '#34d399',
    bgColor: 'rgba(52, 211, 153, 0.14)',
    borderColor: 'rgba(52, 211, 153, 0.45)',
    icon: 'check-circle',
    confidence_label: resolvedConfidence,
    user_action: resolvedConfidence === 'Low' ? 'Consult a specialist.' : 'Trust this image.',
    tooltip: 'Most signs point to a real image.',
    fused_score: fusedScore,
    localization_override_applied: false,
    is_ood_gated: false,
    is_global_overridden: false,
  };
}
