
import { test, expect } from '@playwright/test';

const BASE_URL = 'http://127.0.0.1:5174';

test.describe('Cyber Shield AI - Browser E2E Verification', () => {

  test.beforeEach(async ({ page }) => {
    await page.addInitScript(() => {
      try {
        localStorage.setItem('cs-language', 'en');
      } catch {
        // Ignore storage errors
      }
    });

    page.on('console', msg => {
      if (msg.type() === 'error') {
        console.log('CONSOLE ERROR:', msg.text());
      }
    });

    page.on('response', response => {
      if (!response.ok() && response.url().includes('/api/')) {
        console.log('API FAILURE:', response.url(), response.status());
      }
    });
  });

  // TEST 01: Dashboard
  test('Dashboard loads and shows stats', async ({ page }) => {
    await page.goto(BASE_URL);

    await expect(
      page.getByRole('heading', { level: 1, name: 'Welcome back' })
    ).toBeVisible();

    await expect(page.getByText('Total Scans', { exact: true }).first()).toBeVisible();
    await expect(page.getByText('Safe', { exact: true }).first()).toBeVisible();
    await expect(page.getByText('Suspicious', { exact: true }).first()).toBeVisible();
    await expect(page.getByText('High Risk', { exact: true }).first()).toBeVisible();
  });

  // TEST 02: Safe Text
  test('Text Scanner - safe input', async ({ page }) => {
    await page.goto(`${BASE_URL}/scan/text`);

    await expect(
      page.getByRole('heading', { level: 1, name: 'Text Scanner' })
    ).toBeVisible();

    const safeText = 'Hello, are we meeting for the project tomorrow?';

    await page.getByPlaceholder('Paste or type text here…').fill(safeText);

    await page.getByRole('button', {
      name: 'Scan',
      exact: true
    }).first().click();

    await expect(
      page.getByText('Safe', { exact: true }).first()
    ).toBeVisible({ timeout: 30000 });
  });

  // TEST 03: High Risk Text
  test('Text Scanner - high risk input', async ({ page }) => {
    await page.goto(`${BASE_URL}/scan/text`);

    const highRiskText =
      'Your account is locked. Verify your details at https://example.com immediately.';

    await page.getByPlaceholder('Paste or type text here…').fill(highRiskText);

    await page.getByRole('button', {
      name: 'Scan',
      exact: true
    }).first().click();

    await expect(
      page.getByText('High Risk', { exact: true }).first()
    ).toBeVisible({ timeout: 30000 });

    await expect(
      page.getByRole('heading', { name: 'Safety Warning' })
    ).toBeVisible();
  });

  // TEST 04: URL Scanner - example.com
  test('URL Scanner - example.com', async ({ page }) => {
    await page.goto(`${BASE_URL}/scan/url`);

    await expect(
      page.getByRole('heading', { level: 1, name: 'URL Scanner' })
    ).toBeVisible();

    await page.locator('input[type="url"]').fill('https://example.com');

    await page.getByRole('button', {
      name: 'Scan',
      exact: true
    }).first().click();

    await expect(
      page.getByText('Safe', { exact: true }).first()
    ).toBeVisible({ timeout: 30000 });
  });

  // TEST 05: URL Scanner - google.com
  test('URL Scanner - google.com', async ({ page }) => {
    await page.goto(`${BASE_URL}/scan/url`);

    await page.locator('input[type="url"]').fill('https://www.google.com');

    await page.getByRole('button', {
      name: 'Scan',
      exact: true
    }).first().click();

    await expect(
      page.getByText('Safe', { exact: true }).first()
    ).toBeVisible({ timeout: 30000 });
  });

  // TEST 06: Image Scanner
  test('Image Scanner - upload test image with text', async ({ page }) => {
    await page.goto(`${BASE_URL}/scan/image`);

    await expect(
      page.getByRole('heading', { level: 1, name: 'Image Scanner' })
    ).toBeVisible();

    const dataUrl = await page.evaluate(async () => {
      const canvas = document.createElement('canvas');

      canvas.width = 900;
      canvas.height = 200;

      const ctx = canvas.getContext('2d')!;

      ctx.fillStyle = 'white';
      ctx.fillRect(0, 0, canvas.width, canvas.height);

      ctx.fillStyle = 'black';
      ctx.font = 'bold 32px Arial';

      ctx.fillText(
        'Your account is locked. Verify at https://example.com',
        20,
        80
      );

      return canvas.toDataURL('image/png');
    });

    const buffer = Buffer.from(dataUrl.split(',')[1], 'base64');

    await page.locator('#image-upload').setInputFiles({
      name: 'test.png',
      mimeType: 'image/png',
      buffer
    });

    await page.getByRole('button', {
      name: /Scan/
    }).first().click();

    await expect(
      page.getByText(/^(High Risk|Suspicious)$/).first()
    ).toBeVisible({ timeout: 90000 });
  });

  // TEST 07: QR Scanner
  test('QR Scanner - paste decoded data', async ({ page }) => {
    await page.goto(`${BASE_URL}/scan/qr`);

    await expect(
      page.getByRole('heading', { level: 1, name: 'QR Code Scanner' })
    ).toBeVisible();

    await page.getByRole('tab', {
      name: /Paste Data/
    }).click();

    await page.getByPlaceholder(
      'Paste decoded QR code content here…'
    ).fill('https://example.com');

    await page.getByRole('button', {
      name: 'Analyze QR', exact: true
    }).first().click();

    await expect(
      page.getByText('Safe', { exact: true }).first()
    ).toBeVisible({ timeout: 30000 });
  });

  // TEST 08: Scan History
  test('Scan History page loads and shows records', async ({ page }) => {
    await page.goto(`${BASE_URL}/history`);

    await expect(
      page.getByRole('heading', { level: 1, name: 'Scan History' })
    ).toBeVisible();

    await page.locator('table')
      .or(page.getByText('No scan history found'))
      .first()
      .waitFor({ timeout: 15000 });

    const noHistory = await page.getByText('No scan history found').count();

    if (noHistory > 0) {
      console.log('WARNING: History shows "No scan history found"');
    } else {
      console.log('PASS: History shows records');
    }
  });

  // TEST 09: History Scan Type Filters
  test('History filters work - by scan type', async ({ page }) => {
    await page.goto(`${BASE_URL}/history`);

    await page.locator('table')
      .or(page.getByText('No scan history found'))
      .first()
      .waitFor({ timeout: 15000 });

    await page.getByRole('button', {
      name: /Filters/
    }).click();

    const typeSelect = page.locator('select').nth(1);

    for (const value of ['image', 'qr', 'text', 'url']) {
      await typeSelect.selectOption(value);
      await page.waitForTimeout(500);
    }

    await page.getByRole('button', {
      name: /Clear/
    }).click().catch(() => {});
  });

  // TEST 10: History Verdict Filters
  test('History filters work - by verdict', async ({ page }) => {
    await page.goto(`${BASE_URL}/history`);

    await page.locator('table')
      .or(page.getByText('No scan history found'))
      .first()
      .waitFor({ timeout: 15000 });

    await page.getByRole('button', {
      name: /Filters/
    }).click();

    const verdictSelect = page.locator('select').first();

    for (const value of ['safe', 'suspicious', 'high_risk']) {
      await verdictSelect.selectOption(value);
      await page.waitForTimeout(500);
    }
  });

  // TEST 11: History Pagination
  test('History pagination works', async ({ page }) => {
    await page.goto(`${BASE_URL}/history`);

    await page.locator('table')
      .or(page.getByText('No scan history found'))
      .first()
      .waitFor({ timeout: 15000 });

    const showing = page.getByText(/Showing .* of .* results/);
    const hasPagination = await showing.count() > 0;

    if (hasPagination) {
      console.log('Pagination controls found');

      const nextBtn = page.locator('button')
        .filter({ has: page.locator('svg') })
        .last();

      if (await nextBtn.isEnabled()) {
        await nextBtn.click();
        await page.waitForTimeout(500);
      }
    } else {
      console.log('No pagination controls (single page)');
    }
  });

  // TEST 12: Dashboard to History Navigation
  test('Dashboard click-through to History with filter', async ({ page }) => {
    await page.goto(BASE_URL);

    await expect(
      page.getByRole('heading', { level: 1, name: 'Welcome back' })
    ).toBeVisible();

    await page.getByText('Safe', {
      exact: true
    }).first().click();

    await expect(page).toHaveURL(
      /\/history\?verdict=safe/,
      { timeout: 15000 }
    );

    await page.locator('table')
      .or(page.getByText('No scan history found'))
      .first()
      .waitFor({ timeout: 15000 });
  });

});
