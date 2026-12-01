import assert from 'node:assert';
import { test, describe } from 'node:test';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const cssPath = path.resolve(__dirname, '..', 'index.css');

/**
 * Converts an sRGB 8-bit color component (0-255) to linear color space
 * according to W3C WCAG 2.1 specification.
 */
function sRGBtoLinear(c: number): number {
  const norm = c / 255.0;
  return norm <= 0.04045 ? norm / 12.92 : Math.pow((norm + 0.055) / 1.055, 2.4);
}

/**
 * Calculates relative luminance of an RGB hex string (#RRGGBB).
 */
export function getRelativeLuminance(hex: string): number {
  const cleanHex = hex.replace('#', '').trim();
  if (cleanHex.length !== 6) {
    throw new Error(`Invalid hex color: ${hex}`);
  }
  const r = parseInt(cleanHex.substring(0, 2), 16);
  const g = parseInt(cleanHex.substring(2, 4), 16);
  const b = parseInt(cleanHex.substring(4, 6), 16);

  const rLin = sRGBtoLinear(r);
  const gLin = sRGBtoLinear(g);
  const bLin = sRGBtoLinear(b);

  return 0.2126 * rLin + 0.7152 * gLin + 0.0722 * bLin;
}

/**
 * Calculates WCAG 2.1 contrast ratio between two hex colors.
 */
export function getContrastRatio(foreground: string, background: string): number {
  const l1 = getRelativeLuminance(foreground);
  const l2 = getRelativeLuminance(background);
  const lighter = Math.max(l1, l2);
  const darker = Math.min(l1, l2);
  return (lighter + 0.05) / (darker + 0.05);
}

/**
 * Parses CSS custom properties (--token: #hex) from CSS file.
 */
function parseCssTokens(content: string): Map<string, string> {
  const tokens = new Map<string, string>();
  const regex = /(--[\w-]+):\s*(#[0-9a-fA-F]{6});/g;
  let match: RegExpExecArray | null;
  while ((match = regex.exec(content)) !== null) {
    tokens.set(match[1], match[2].toLowerCase());
  }
  return tokens;
}

describe('WCAG AA Light Theme Contrast Regression Test (Priority 7)', () => {
  const cssContent = fs.readFileSync(cssPath, 'utf-8');
  const tokens = parseCssTokens(cssContent);

  const requiredPairs: Array<{
    name: string;
    textToken: string;
    bgToken: string;
    minRatio: number;
  }> = [
    { name: 'Success (Auth / Safe)', textToken: '--success-text', bgToken: '--success-bg', minRatio: 4.5 },
    { name: 'Warning (Uncertain / Heuristic)', textToken: '--warning-text', bgToken: '--warning-bg', minRatio: 4.5 },
    { name: 'Danger (Manipulated / OOD)', textToken: '--danger-text', bgToken: '--danger-bg', minRatio: 4.5 },
    { name: 'Info (Status / Header)', textToken: '--info-text', bgToken: '--info-bg', minRatio: 4.5 },
    { name: 'Neutral (Muted Badges)', textToken: '--neutral-text', bgToken: '--neutral-bg', minRatio: 4.5 },
    { name: 'Purple (OOD Safety Gate)', textToken: '--purple-text', bgToken: '--purple-bg', minRatio: 4.5 },
    { name: 'Primary Text on White Card', textToken: '--text-primary', bgToken: '--bg-card', minRatio: 4.5 },
    { name: 'Secondary Text on White Card', textToken: '--text-secondary', bgToken: '--bg-card', minRatio: 4.5 },
    { name: 'Primary Text on Tertiary Panel', textToken: '--text-primary', bgToken: '--bg-tertiary', minRatio: 4.5 },
    { name: 'Secondary Text on Tertiary Panel', textToken: '--text-secondary', bgToken: '--bg-tertiary', minRatio: 4.5 },
  ];

  for (const pair of requiredPairs) {
    test(`${pair.name}: ${pair.textToken} on ${pair.bgToken} passes WCAG AA (>= ${pair.minRatio}:1)`, () => {
      const textColor = tokens.get(pair.textToken);
      const bgColor = tokens.get(pair.bgToken);

      assert.ok(textColor, `CSS token ${pair.textToken} must be defined in index.css`);
      assert.ok(bgColor, `CSS token ${pair.bgToken} must be defined in index.css`);

      const ratio = getContrastRatio(textColor, bgColor);
      assert.ok(
        ratio >= pair.minRatio,
        `Contrast ratio for ${pair.name} (${textColor} on ${bgColor}) is ${ratio.toFixed(2)}:1, which is below the WCAG AA threshold of ${pair.minRatio}:1`
      );
    });
  }

  test('All semantic tokens exist in index.css', () => {
    const requiredTokens = [
      '--success-text',
      '--success-bg',
      '--success-border',
      '--warning-text',
      '--warning-bg',
      '--warning-border',
      '--danger-text',
      '--danger-bg',
      '--danger-border',
      '--info-text',
      '--info-bg',
      '--info-border',
      '--neutral-text',
      '--neutral-bg',
      '--neutral-border',
      '--purple-text',
      '--purple-bg',
      '--purple-border',
      '--text-primary',
      '--text-secondary'
    ];

    for (const token of requiredTokens) {
      assert.ok(tokens.has(token), `Missing semantic token: ${token}`);
    }
  });
});
