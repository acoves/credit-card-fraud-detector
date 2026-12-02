import http from "k6/http";
import { check } from "k6";
import { Counter } from "k6/metrics";

const SCENARIO = __ENV.SCENARIO || "steady";
const TARGET_URL = __ENV.TARGET_URL || "http://api:8000";

const degradedCount = new Counter("tollgate_degraded_responses");

const scenarioConfigs = {
  steady: {
    executor: "constant-arrival-rate",
    rate: 300,
    timeUnit: "1s",
    duration: "30s",
    preAllocatedVUs: 60,
    maxVUs: 150,
  },
  ramp: {
    executor: "ramping-arrival-rate",
    startRate: 100,
    timeUnit: "1s",
    preAllocatedVUs: 80,
    maxVUs: 200,
    stages: [
      { target: 300, duration: "10s" },
      { target: 500, duration: "15s" },
      { target: 500, duration: "5s" },
    ],
  },
  spike: {
    executor: "ramping-arrival-rate",
    startRate: 100,
    timeUnit: "1s",
    preAllocatedVUs: 80,
    maxVUs: 250,
    stages: [
      { target: 100, duration: "5s" },
      { target: 600, duration: "10s" },
      { target: 600, duration: "5s" },
      { target: 100, duration: "10s" },
    ],
  },
  retry_storm: {
    executor: "constant-arrival-rate",
    rate: 200,
    timeUnit: "1s",
    duration: "20s",
    preAllocatedVUs: 50,
    maxVUs: 120,
  },
};

export const options = {
  scenarios: {
    active: scenarioConfigs[SCENARIO] || scenarioConfigs.steady,
  },
  thresholds: {
    http_req_failed: ["rate<0.005"],
  },
};

const MCCS = ["5411", "5812", "5999", "5732", "4111"];
const CHANNELS = ["pos", "ecom", "contactless"];

export default function () {
  const iter = __ITER;
  const vu = __VU;
  const txId =
    SCENARIO === "retry_storm"
      ? `k6-retry-${(vu * 100 + iter) % 50}`
      : `k6-${SCENARIO}-${vu}-${iter}-${Date.now()}`;

  const cardBucket = (vu * 31 + iter) % 500;
  const merchBucket = (vu * 17 + iter) % 100;

  const payload = JSON.stringify({
    transaction_id: txId,
    card_id: `card_${String(cardBucket).padStart(5, "0")}`,
    merchant_id: `merch_${String(merchBucket).padStart(4, "0")}`,
    amount: Number((12.5 + ((iter * 19 + vu) % 240)).toFixed(2)),
    currency: "EUR",
    timestamp: new Date().toISOString(),
    lat: 40.4168 + ((cardBucket % 10) - 5) * 0.01,
    lon: -3.7038 + ((merchBucket % 10) - 5) * 0.01,
    channel: CHANNELS[(vu + iter) % CHANNELS.length],
    mcc: MCCS[(vu + iter) % MCCS.length],
    device_id: `dev_${String(cardBucket).padStart(5, "0")}`,
  });

  const res = http.post(`${TARGET_URL}/v1/score`, payload, {
    headers: { "Content-Type": "application/json" },
    timeout: "5s",
  });

  const ok = check(res, {
    "status is 200": (r) => r.status === 200,
    "valid decision payload": (r) => {
      if (r.status !== 200) return false;
      const body = r.json();
      return (
        body &&
        (body.decision === "approve" ||
          body.decision === "challenge" ||
          body.decision === "decline") &&
        typeof body.fraud_probability === "number"
      );
    },
  });

  if (ok) {
    const body = res.json();
    if (body && body.degraded === true) {
      degradedCount.add(1);
    }
  }
}
