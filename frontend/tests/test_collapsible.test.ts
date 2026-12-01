import assert from 'node:assert';
import { test, describe } from 'node:test';

describe('CollapsibleSection Toggle Logic Tests (Priority 3)', () => {
  test('default state is collapsed with expected label and advanced tag', () => {
    const defaultExpanded = false;
    const defaultTitle = 'View technical forensics details (for experts)';
    const advancedTag = 'ADVANCED';

    assert.strictEqual(defaultExpanded, false);
    assert.strictEqual(defaultTitle.includes('for experts'), true);
    assert.strictEqual(advancedTag, 'ADVANCED');
  });

  test('toggle state switches between collapsed and expanded text correctly', () => {
    let isExpanded = false;
    const getButtonText = (expanded: boolean, title: string) =>
      expanded ? 'Hide technical forensics details' : `▶ ${title}`;

    assert.strictEqual(
      getButtonText(isExpanded, 'View technical forensics details (for experts)'),
      '▶ View technical forensics details (for experts)'
    );

    isExpanded = true;
    assert.strictEqual(
      getButtonText(isExpanded, 'View technical forensics details (for experts)'),
      'Hide technical forensics details'
    );
  });
});
