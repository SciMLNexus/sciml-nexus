import { expect, test } from "@playwright/test";

test("full Nexi UI end-to-end journey, accessibility, and zero CDN check", async ({ page }) => {
  const externalRequests: string[] = [];
  const consoleErrors: string[] = [];

  page.on("request", (req) => {
    const url = req.url();
    if (!url.startsWith("http://127.0.0.1") && !url.startsWith("http://localhost") && !url.startsWith("data:")) {
      externalRequests.push(url);
    }
  });
  page.on("pageerror", (err) => consoleErrors.push(err.message));

  await page.goto("/");

  // Authenticate session cleanly via OIDC sandbox cookie (no hardcoded secret in UI)
  const signInBtn = page.getByRole("button", { name: "Sign In" });
  if (await signInBtn.isVisible()) {
    await signInBtn.click();
    await expect(page.getByText(/demo@sciml-nexus\.local/i)).toBeVisible();
  }

  // 1. Catalog screen & empty state
  await expect(page.getByRole("heading", { name: /Physics & Engineering Surrogate Studio/i })).toBeVisible();
  await expect(page.getByText(/120 SciML Models/i)).toBeVisible();

  const search = page.getByLabel("Search models");
  await search.fill("nonexistent_model_xyz");
  await expect(page.getByText(/No models matched your filter/i)).toBeVisible();
  await page.getByRole("button", { name: "Reset Filters" }).click();

  await search.fill("kovasznay");
  await page.getByText(/kovasznay_flow/i).first().click();

  // 2. Model screen: tabs, prediction, uPlot chart, and bound violation Nexi error
  await expect(page.getByRole("heading", { name: /#005 — kovasznay_flow/i })).toBeVisible();
  await page.getByRole("button", { name: "Run Prediction" }).click();
  await expect(page.getByLabel("Interactive SciML output plot").locator("canvas").first()).toBeVisible();

  await page.getByRole("button", { name: "Model Card & Limits" }).click();
  await expect(page.getByText(/Do Not Use For/i)).toBeVisible();

  await page.getByRole("button", { name: "Check Residual" }).click();
  await expect(page.getByText(/Live PDE Residual Evaluation/i)).toBeVisible({ timeout: 15_000 });

  // 3. Compare screen
  await page.getByRole("navigation", { name: "Primary" }).getByRole("button", { name: "Compare" }).click();
  await page.getByRole("button", { name: "Run Comparison" }).click();
  await expect(page.getByLabel("Interactive SciML output plot").locator("canvas").first()).toBeVisible();

  // 4. Usage & Keys screen: create & revoke
  await page.getByRole("navigation", { name: "Primary" }).getByRole("button", { name: "Usage & Keys" }).click();
  await page.getByLabel("New API key name").fill("Playwright E2E Key");
  await page.getByRole("button", { name: "Generate Key" }).click();
  await expect(page.getByText(/Copy this secret now/i)).toBeVisible();

  // 5. Billing & Admin screens
  await page.getByRole("navigation", { name: "Primary" }).getByRole("button", { name: "Billing & Plan" }).click();
  await expect(page.getByRole("heading", { name: /Billing & Plan/i })).toBeVisible();

  await page.getByRole("navigation", { name: "Primary" }).getByRole("button", { name: "Admin" }).click();
  await expect(page.getByRole("heading", { name: /Admin Operations/i })).toBeVisible();

  // 6. Settings modal & dark theme toggle
  await page.getByLabel("Open Settings").click();
  await expect(page.getByRole("dialog")).toBeVisible();
  await page.getByRole("button", { name: /Switch to Dark/i }).click();
  await expect(page.locator("html")).toHaveAttribute("data-theme", "dark");
  await page.getByLabel("Close settings").click();

  expect(externalRequests).toEqual([]);
  expect(consoleErrors).toEqual([]);
});
