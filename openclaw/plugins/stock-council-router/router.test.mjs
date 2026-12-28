import assert from "node:assert/strict";
import test from "node:test";

import { handleStockCouncilDispatch, validateCouncilBaseUrl } from "./router.js";

test("returns the council preview for an inbound WhatsApp ticker", async () => {
  let requestedUrl;
  const response = await handleStockCouncilDispatch(
    { channel: "whatsapp", content: "NVDA", isGroup: false },
    {},
    {
      fetchImpl: async (url) => {
        requestedUrl = url;
        return {
          ok: true,
          json: async () => ({ message_preview: "COUNCIL HOLD: NVDA (WEEK)" }),
        };
      },
    },
  );

  assert.equal(requestedUrl.pathname, "/api/recommendations/symbol/NVDA");
  assert.equal(requestedUrl.searchParams.get("horizon"), "WEEK");
  assert.deepEqual(response, {
    handled: true,
    text: "COUNCIL HOLD: NVDA (WEEK)",
  });
});

test("accepts portable literal loopback origins and normalizes the root", async () => {
  for (const baseUrl of ["http://localhost:5010/", "http://127.0.0.1:5001", "http://[::1]:5012/", "http://localhost"]) {
    let observed;
    await handleStockCouncilDispatch({ channel: "whatsapp", content: "NVDA" }, {}, {
      baseUrl,
      fetchImpl: async (url, options) => {
        observed = { url, options };
        return { ok: true, json: async () => ({ message_preview: "COUNCIL HOLD" }) };
      },
    });
    assert.equal(observed.url.origin, validateCouncilBaseUrl(baseUrl));
    assert.equal(observed.url.pathname, "/api/recommendations/symbol/NVDA");
    assert.equal(observed.options.redirect, "error");
  }
});

test("rejects remote origins, credentials, disguised loopback hosts and non-root URLs without fetching or falling through", async () => {
  const invalid = ["https://localhost:5001", "http://example.com:5001", "http://127.1:5001", "http://2130706433:5001",
    "http://127.0.0.2:5001", "http://0.0.0.0:5001", "http://localhost.evil.test:5001", "http://user:pass@localhost:5001",
    "http://localhost:5001/api", "http://localhost:5001/?key=secret", "http://localhost:5001/#section",
    "http://localhost:0", "http://localhost:65536", "http://localhost:NaN", "http://localhost:Infinity",
    "http://localhost:", "http://localhost:5001/\n", "http://%6cocalhost:5001", "file:///tmp/socket", null, 5001];
  for (const baseUrl of invalid) {
    let fetched = false;
    assert.throws(() => validateCouncilBaseUrl(baseUrl));
    const result = await handleStockCouncilDispatch({ channel: "whatsapp", content: "NVDA" }, {}, {
      baseUrl,
      logger: { error() {} },
      fetchImpl: async () => { fetched = true; throw new Error("Must not fetch"); },
    });
    assert.equal(fetched, false, String(baseUrl));
    assert.equal(result.handled, true);
  }
});

test("ignores messages that are not direct WhatsApp ticker requests", async () => {
  assert.equal(
    await handleStockCouncilDispatch({ channel: "telegram", content: "NVDA" }),
    undefined,
  );
  assert.equal(
    await handleStockCouncilDispatch({
      channel: "whatsapp",
      content: "NVDA",
      isGroup: true,
    }),
    undefined,
  );
});
