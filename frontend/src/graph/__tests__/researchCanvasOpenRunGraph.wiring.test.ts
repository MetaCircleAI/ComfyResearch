/**
 * Task 11 fix review (Finding 1): `openRunGraphInNewProject` must surface a
 * failed `fetchRunRecord` (404 / network error) to the user the same way the
 * file's other async handlers do (e.g. `deleteTemplateEntry`), instead of
 * leaving an unhandled promise rejection with zero feedback.
 *
 * `ResearchCanvas` is a 6000+ line component wired to ReactFlow, several
 * contexts, and browser-only APIs; mounting it in a unit test to exercise
 * this one promise-rejection path is impractical (no existing test in this
 * repo renders the full component — see `canvasNodeGesture.test.ts`'s
 * "ResearchCanvas wiring" suite for the established alternative). This test
 * follows that same established source-wiring pattern instead.
 */
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { describe, expect, it } from "vitest";

const canvasSource = readFileSync(
  resolve(process.cwd(), "src/components/ResearchCanvas.tsx"),
  "utf-8",
);

function extractFunctionSource(name: string): string {
  const start = canvasSource.indexOf(`const ${name} = useCallback(`);
  expect(start, `${name} not found in ResearchCanvas.tsx`).toBeGreaterThanOrEqual(0);
  const end = canvasSource.indexOf("\n  }, [", start);
  expect(end, `${name}'s closing "}, [...]" not found`).toBeGreaterThan(start);
  return canvasSource.slice(start, end);
}

describe("openRunGraphInNewProject wiring", () => {
  const fnSource = extractFunctionSource("openRunGraphInNewProject");

  it("fetches the run record", () => {
    expect(fnSource).toContain("fetchRunRecord(runId)");
  });

  it("catches a failed fetch instead of leaving an unhandled rejection", () => {
    expect(fnSource).toContain(".catch(");
  });

  it("surfaces the failure via setNotice, matching the file's other error handlers", () => {
    const catchIdx = fnSource.indexOf(".catch(");
    const catchBody = fnSource.slice(catchIdx);
    expect(catchBody).toContain("setNotice(");
    // Same shape as deleteTemplateEntry's catch: prefer the real Error
    // message, fall back to a short static string.
    expect(catchBody).toMatch(/e instanceof Error \? e\.message : ".+"/);
  });
});
