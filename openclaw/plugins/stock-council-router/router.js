import { parseTickerRequest } from "./parser.js";

export const COUNCIL_BASE_URL = "http://127.0.0.1:5001";

export function validateCouncilBaseUrl(value = COUNCIL_BASE_URL) {
  if (typeof value !== "string" || value.trim() !== value) {
    throw new Error("Council base URL must be an HTTP loopback origin.");
  }
  const match = value.match(/^http:\/\/(localhost|127\.0\.0\.1|\[::1\])(?::([0-9]{1,5}))?\/?$/);
  if (!match || (match[2] !== undefined && (Number(match[2]) < 1 || Number(match[2]) > 65535))) {
    throw new Error("Council base URL must be an HTTP loopback origin with a valid port.");
  }
  return new URL(value).origin;
}

export async function handleStockCouncilDispatch(
  event,
  ctx = {},
  {
    baseUrl = COUNCIL_BASE_URL,
    fetchImpl = fetch,
    logger = console,
  } = {},
) {
  const channel = String(event.channel || ctx.channelId || "").toLowerCase();
  if (channel !== "whatsapp" || event.isGroup) return;

  const request = parseTickerRequest(event.content);
  if (!request) return;

  try {
    const url = new URL(
      `/api/recommendations/symbol/${encodeURIComponent(request.symbol)}`,
      validateCouncilBaseUrl(baseUrl),
    );
    url.searchParams.set("horizon", request.horizon);
    const response = await fetchImpl(url, {
      signal: AbortSignal.timeout(180_000),
      redirect: "error",
    });
    const result = await response.json();
    if (!response.ok || !result.message_preview) {
      return {
        handled: true,
        text: `Council could not analyze ${request.symbol}: ${result.error || response.statusText}.`,
      };
    }
    return { handled: true, text: String(result.message_preview) };
  } catch (error) {
    logger.error(`Stock council request failed for ${request.symbol}: ${error}`);
    return {
      handled: true,
      text: `Council service is temporarily unavailable for ${request.symbol}. Please try again.`,
    };
  }
}
