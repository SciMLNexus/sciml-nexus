export interface ModelSummary {
  id: string;
  name: string;
  domain: string;
  backbone: string;
  template: string;
  tier: string;
  status: string;
  release_status: "production" | "preview" | "hidden";
  killed: boolean;
  target_rel_l2: number;
  rel_l2: number | null;
  met_target: boolean | null;
  inputs: string[];
  outputs: string[];
  trained: boolean;
}

export interface CoordinateField {
  name: string;
  bounds: [number, number];
  unit: string;
  dtype: string;
}

export interface ModelDetail {
  model_id: string;
  model_version: string;
  spec: {
    id: string;
    name: string;
    domain: string;
    backbone: string;
    template: string;
    tier: string;
    status: string;
    coord_keys: string[];
    bounds: Record<string, [number, number]>;
    params: Record<string, { value: number; unit: string }>;
    outputs: string[];
    target_rel_l2: number;
    reference: { kind: string; method: string };
  };
  release_status: "production" | "preview" | "hidden";
  killed: boolean;
  validation: {
    rel_l2?: number | null;
    residual_norm?: number;
    met_target?: boolean;
    date?: string;
    git_commit?: string;
    seed?: number;
  };
  model_card: string;
  input_schema: {
    input_dim: number;
    coord_keys: string[];
    coordinates: CoordinateField[];
    outputs: string[];
  };
  trained: boolean;
}

export interface PredictResponse {
  model_id: string;
  model_version: string;
  tier: string;
  status: string;
  release_status: string;
  request_id: string;
  latency_ms: number;
  runtime: string;
  extrapolating: boolean;
  validity: {
    in_domain: boolean;
    target_rel_l2: number;
    measured_rel_l2?: number | null;
    met_target?: boolean | null;
    residual_norm?: number | null;
  };
  outputs: string[];
  predictions: number[][];
}

export interface ResidualResponse {
  model_id: string;
  latency_ms: number;
  extrapolating: boolean;
  residuals: Record<string, number[][]>;
}

export class ApiClientError extends Error {
  status: number;
  code: string;
  requestId?: string;
  constructor(status: number, code: string, message: string, requestId?: string) {
    super(message);
    this.status = status;
    this.code = code;
    this.requestId = requestId;
  }
}

export function getStoredApiKey(): string {
  return localStorage.getItem("sciml_api_key") ?? "";
}

export function setStoredApiKey(key: string): void {
  const clean = key.trim();
  if (clean) {
    localStorage.setItem("sciml_api_key", clean);
  } else {
    localStorage.removeItem("sciml_api_key");
  }
}

export async function apiFetch<T>(path: string, init: RequestInit = {}): Promise<T> {
  const apiKey = getStoredApiKey();
  const headers = new Headers(init.headers);
  if (!headers.has("Content-Type") && init.body) {
    headers.set("Content-Type", "application/json");
  }
  if (apiKey && !headers.has("X-API-Key")) {
    headers.set("X-API-Key", apiKey);
  }
  const resp = await fetch(path, { ...init, headers, credentials: "include" });
  if (!resp.ok) {
    let code = `HTTP_${resp.status}`;
    let msg = resp.statusText;
    let rid: string | undefined;
    try {
      const errBody = await resp.json();
      if (errBody?.error) {
        code = errBody.error.code || code;
        msg = errBody.error.message || msg;
        rid = errBody.error.request_id;
      }
    } catch {
      /* ignore parse error */
    }
    throw new ApiClientError(resp.status, code, msg, rid);
  }
  return resp.json() as Promise<T>;
}
