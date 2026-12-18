import { expect, test } from "@playwright/test";

const TOKEN = "e2e-token";

test("decide the gates of a run in the browser", async ({ page }) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  const gate = page.getByRole("region", { name: "Review gate" });
  const steps = page.getByRole("navigation", { name: "Steps" });

  await page.goto(`/?token=${TOKEN}`);
  // the token moved into a cookie
  await expect(page).toHaveURL(/\/$/);
  await expect(
    page.getByRole("heading", { name: "Setup waits for your decision" }),
  ).toBeVisible({ timeout: 60_000 });

  await page.getByRole("link", { name: /Review the results/ }).click();
  await expect(page.getByRole("heading", { name: "0 · Setup" })).toBeVisible();
  await expect(page.locator("canvas").first()).toBeVisible();
  await page.getByRole("button", { name: "Accept proposal" }).click();
  await expect(gate.getByText("decided (user)")).toBeVisible();

  // the server goes on by itself and stops at the next gate
  await steps.getByRole("link", { name: /Parameter selection/ }).click();
  await expect(gate.getByText("waiting for a decision")).toBeVisible({
    timeout: 60_000,
  });
  await expect(page.getByRole("checkbox", { name: "k1" })).toBeChecked();
  await expect(page.getByRole("table").first()).toBeVisible();
  await page.getByRole("button", { name: "Decide as edited" }).click();
  await expect(gate.getByText("decided (user)")).toBeVisible();

  // the fit runs; its gate shows the data with the fit and the starts
  await steps.getByRole("link", { name: /Fit/ }).click();
  await expect(gate.getByText("waiting for a decision")).toBeVisible({
    timeout: 90_000,
  });
  await expect(page.getByText("Multi-start")).toBeVisible();
  expect(await page.locator("canvas").count()).toBeGreaterThanOrEqual(2);

  // pausing goes through the run directory
  await page.getByRole("button", { name: "Pause" }).click();
  await expect(page.getByRole("button", { name: "Unpause" })).toBeVisible();
  await page.getByRole("button", { name: "Unpause" }).click();
  await expect(page.getByRole("button", { name: "Pause" })).toBeVisible();

  expect(errors).toEqual([]);
});

test("the report renders from its inlined views, light in a dark OS", async ({
  page,
}) => {
  const errors: string[] = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await page.emulateMedia({ colorScheme: "dark" });
  const res = await page.request.get("/api/report", {
    headers: { authorization: `Bearer ${TOKEN}` },
  });
  expect(res.ok()).toBe(true);
  const html = await res.text();
  // nothing to load: the page is rendered from its own content
  await page.route("**/*", (route) => route.abort());
  await page.setContent(html);
  await expect(page.getByRole("heading", { name: "0 · Setup" })).toBeVisible();
  await expect(page.locator("canvas").first()).toBeVisible();
  await expect(
    page.getByRole("heading", { name: "Observables" }),
  ).toBeVisible();
  expect(
    await page.evaluate(
      () => getComputedStyle(document.documentElement).colorScheme,
    ),
  ).toBe("light");
  // the colours follow color-scheme, not only the OS: light here, dark when
  // the page asks for it
  const light = await page.evaluate(
    () => getComputedStyle(document.body).backgroundColor,
  );
  const dark = await page.evaluate(() => {
    document.documentElement.style.colorScheme = "dark";
    return getComputedStyle(document.body).backgroundColor;
  });
  expect(dark).not.toBe(light);
  expect(errors).toEqual([]);
});

test("the theme toggle sets the colour scheme and keeps it", async ({
  page,
}) => {
  const scheme = () =>
    page.evaluate(() => document.documentElement.style.colorScheme);
  const background = () =>
    page.evaluate(() => getComputedStyle(document.body).backgroundColor);
  await page.goto(`/?token=${TOKEN}`);
  await expect(page).toHaveURL(/\/$/);
  expect(await scheme()).toBe("light dark");
  await expect(page.getByRole("radio", { name: "System" })).toBeChecked();

  // a light OS: the toggle alone switches the resolved colours
  const system = await background();
  await page.getByRole("radio", { name: "Dark" }).check();
  expect(await scheme()).toBe("dark");
  // the background may still be transitioning: wait for the change, and take
  // the settled dark colour after the reload
  await expect.poll(background).not.toBe(system);
  await page.reload();
  expect(await scheme()).toBe("dark");
  const dark = await background();
  expect(dark).not.toBe(system);
  await expect(page.getByRole("radio", { name: "Dark" })).toBeChecked();

  await page.getByRole("radio", { name: "Light" }).check();
  await page.reload();
  expect(await scheme()).toBe("light");
  expect(await background()).toBe(system);

  await page.getByRole("radio", { name: "System" }).check();
  await page.reload();
  expect(await scheme()).toBe("light dark");
  expect(
    await page.evaluate(() => localStorage.getItem("mxlpy-lab-theme")),
  ).toBeNull();
});

test("chart series switch to the dark RWTH variants in dark mode", async ({
  page,
}) => {
  // exact pixels of the first palette colours (lines are drawn opaque)
  const LIGHT = ["0,97,101", "97,33,88", "0,84,159", "227,0,102"];
  const DARK = ["70,147,151", "156,87,144", "43,114,192", "254,61,126"];
  const counts = () =>
    page.evaluate(
      ([light, dark]) => {
        const n = { light: 0, dark: 0 };
        for (const canvas of document.querySelectorAll("canvas")) {
          const { data } = canvas
            .getContext("2d")!
            .getImageData(0, 0, canvas.width, canvas.height);
          for (let i = 0; i < data.length; i += 4) {
            if (data[i + 3] !== 255) continue;
            const rgb = `${data[i]},${data[i + 1]},${data[i + 2]}`;
            if (light.includes(rgb)) n.light++;
            else if (dark.includes(rgb)) n.dark++;
          }
        }
        return n;
      },
      [LIGHT, DARK],
    );
  await page.goto(`/?token=${TOKEN}`);
  await page.getByRole("radio", { name: "Light" }).check();
  await page.getByRole("link", { name: /Review the results/ }).click();
  await expect(page.locator("canvas").first()).toBeVisible();
  await expect.poll(async () => (await counts()).light).toBeGreaterThan(0);
  expect((await counts()).dark).toBe(0);

  await page.getByRole("radio", { name: "Dark" }).check();
  await expect.poll(async () => (await counts()).dark).toBeGreaterThan(0);
  expect((await counts()).light).toBe(0);
});
