import assert from 'node:assert';
import { test, describe } from 'node:test';
import * as fs from 'node:fs';
import * as path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const frontendRoot = path.resolve(__dirname, '..');

describe('Deepshield AI Branding & Light Theme Tests (Phase 49)', () => {
  test('index.html contains rebranded page title', () => {
    const htmlPath = path.join(frontendRoot, 'index.html');
    const content = fs.readFileSync(htmlPath, 'utf-8');
    assert.ok(
      content.includes('<title>Deepshield AI — Deepfake Detection</title>'),
      'index.html should have the Deepshield AI title'
    );
    assert.strictEqual(
      content.toLowerCase().includes('forensic vision'),
      false,
      'index.html should not contain Forensic Vision'
    );
  });

  test('Header component displays DEEPSHIELD AI title and brand icon', () => {
    const headerPath = path.join(frontendRoot, 'src', 'components', 'Header.tsx');
    const content = fs.readFileSync(headerPath, 'utf-8');
    assert.ok(
      content.includes('<h1>DEEPSHIELD AI</h1>'),
      'Header should display <h1>DEEPSHIELD AI</h1>'
    );
    assert.strictEqual(
      content.includes('FORENSIC VISION'),
      false,
      'Header should not contain FORENSIC VISION'
    );
  });

  test('Dashboard and API services use Deepshield AI in fallback messages', () => {
    const dashboardPath = path.join(frontendRoot, 'src', 'pages', 'Dashboard.tsx');
    const apiPath = path.join(frontendRoot, 'src', 'services', 'api.ts');

    const dashboardContent = fs.readFileSync(dashboardPath, 'utf-8');
    const apiContent = fs.readFileSync(apiPath, 'utf-8');

    assert.ok(
      dashboardContent.includes('Unable to connect to Deepshield AI backend.'),
      'Dashboard should have updated health fallback'
    );
    assert.ok(
      apiContent.includes("app_name: 'Deepshield AI API'"),
      'API should report Deepshield AI API as app_name fallback'
    );
    assert.ok(
      apiContent.includes('Network error or failed to connect to Deepshield AI backend.'),
      'API should report Deepshield AI in error messages'
    );
  });

  test('index.css contains verified light theme tokens', () => {
    const cssPath = path.join(frontendRoot, 'src', 'index.css');
    const content = fs.readFileSync(cssPath, 'utf-8');

    assert.ok(content.includes('--bg-primary: #f7f9fc'), 'Should have light page bg');
    assert.ok(content.includes('--bg-card: #ffffff'), 'Should have white card bg');
    assert.ok(content.includes('--bg-tertiary: #f1f5f9'), 'Should have light tertiary panels');
    assert.ok(content.includes('--text-main: #0f172a'), 'Should have dark high-contrast text');
    assert.ok(content.includes('--text-muted: #475569'), 'Should have slate-600 muted text');
    assert.ok(content.includes('--cyan-primary: #0891b2'), 'Should have contrast-adjusted cyan');
    assert.ok(content.includes('--border-color: #e2e8f0'), 'Should have light borders');
  });

  test('No user-facing Forensic Vision branding exists in src directory', () => {
    const srcDir = path.join(frontendRoot, 'src');

    function searchDir(dir: string): string[] {
      const results: string[] = [];
      const entries = fs.readdirSync(dir, { withFileTypes: true });
      for (const entry of entries) {
        const fullPath = path.join(dir, entry.name);
        if (entry.isDirectory()) {
          results.push(...searchDir(fullPath));
        } else if (/\.(tsx|ts|html|css)$/.test(entry.name)) {
          const content = fs.readFileSync(fullPath, 'utf-8');
          if (/forensic\s+vision/i.test(content)) {
            results.push(fullPath);
          }
        }
      }
      return results;
    }

    const matches = searchDir(srcDir);
    assert.deepStrictEqual(
      matches,
      [],
      `Found residual 'Forensic Vision' user-facing strings in: ${matches.join(', ')}`
    );
  });
});
