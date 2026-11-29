export const FIVE_CATEGORIES = [
  "cardboard",
  "glass",
  "metal",
  "paper",
  "plastic",
] as const;

export type FiveCategory = (typeof FIVE_CATEGORIES)[number];

export const CATEGORY_DISPLAY_NAMES: Record<FiveCategory, string> = {
  cardboard: "Cardboard",
  glass: "Glass",
  metal: "Metal",
  paper: "Paper",
  plastic: "Plastic",
};

export const SUPPORTED_EXTENSIONS = [
  ".jpg",
  ".jpeg",
  ".png",
  ".webp",
  ".bmp",
  ".tiff",
  ".tif",
] as const;

export const SUPPORTED_MIME_TYPES = new Set<string>([
  "image/jpeg",
  "image/jpg",
  "image/pjpeg",
  "image/png",
  "image/webp",
  "image/bmp",
  "image/x-ms-bmp",
  "image/tiff",
]);

export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024; // 10 MB

export const OPEN_WORLD_WARNING_TEXT =
  "SmartWaste AI currently supports five waste categories. Unknown, mixed, and unsupported materials may be incorrectly classified. Predictions should not be treated as reliable open-world waste recognition.";

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  device: string | null;
  model_identifier: string;
  supported_classes: string[];
  closed_set_disclaimer: string;
  error: string | null;
}

export interface PredictionResponse {
  predicted_category: string;
  confidence: number;
  class_probabilities: Record<string, number>;
  inference_time_ms: number;
  model_identifier: string;
  is_low_confidence: boolean;
  warning: string | null;
  closed_set_disclaimer: string;
}

export interface ApiErrorPayload {
  error_code?: string;
  detail?: string;
}

export class ApiClientError extends Error {
  public readonly statusCode?: number;
  public readonly errorCode: string;

  constructor(message: string, errorCode: string, statusCode?: number) {
    super(message);
    this.name = "ApiClientError";
    this.errorCode = errorCode;
    this.statusCode = statusCode;
  }
}

export function getApiBaseUrl(): string {
  const raw = import.meta.env.VITE_API_BASE_URL;
  const configured = typeof raw === "string" && raw.trim() ? raw.trim() : "http://127.0.0.1:8000";
  return configured.replace(/\/+$/, "");
}

export function formatCategoryLabel(category: string): string {
  const normalized = category.trim().toLowerCase() as FiveCategory;
  if (normalized in CATEGORY_DISPLAY_NAMES) {
    return CATEGORY_DISPLAY_NAMES[normalized];
  }
  if (!category.trim()) {
    return "Unknown";
  }
  return category.trim().charAt(0).toUpperCase() + category.trim().slice(1);
}

export function validateSelectedImageFile(file: File | null | undefined): string | null {
  if (!file) {
    return "Please select or drop an image file before running prediction.";
  }

  if (file.size === 0) {
    return "Uploaded file is empty (0 bytes). Please choose a valid waste image.";
  }

  if (file.size > MAX_UPLOAD_BYTES) {
    const sizeMb = (file.size / (1024 * 1024)).toFixed(2);
    return `Selected file is ${sizeMb} MB, exceeding the strict 10 MB maximum upload limit.`;
  }

  const lowerName = file.name.toLowerCase();
  const hasSupportedExt = SUPPORTED_EXTENSIONS.some((ext) => lowerName.endsWith(ext));
  if (!hasSupportedExt) {
    return `Unsupported file extension for "${file.name}". Allowed formats: ${SUPPORTED_EXTENSIONS.join(", ")}.`;
  }

  if (file.type && !SUPPORTED_MIME_TYPES.has(file.type.toLowerCase())) {
    return `Unsupported image file type "${file.type}". Please choose a valid JPG, PNG, WEBP, BMP, or TIFF image.`;
  }

  return null;
}

async function parseErrorResponse(response: Response): Promise<ApiClientError> {
  let payload: ApiErrorPayload | null = null;
  try {
    payload = (await response.json()) as ApiErrorPayload;
  } catch {
    payload = null;
  }

  const code = payload?.error_code || `HTTP_${response.status}`;
  const fallbackByStatus =
    response.status === 413
      ? "Uploaded image exceeds the 10 MB maximum size limit."
      : response.status === 415
        ? "Unsupported image format or media type."
        : response.status === 503
          ? "Backend five-class model is currently unavailable."
          : `Request failed with status ${response.status}.`;

  return new ApiClientError(payload?.detail || fallbackByStatus, code, response.status);
}

export async function checkBackendHealth(signal?: AbortSignal): Promise<HealthResponse> {
  const baseUrl = getApiBaseUrl();
  let response: Response;
  try {
    response = await fetch(`${baseUrl}/health`, {
      method: "GET",
      headers: { Accept: "application/json" },
      signal,
    });
  } catch {
    throw new ApiClientError(
      `Backend service is unavailable at ${baseUrl}. Start the FastAPI server and try again.`,
      "BACKEND_UNAVAILABLE"
    );
  }

  const data = (await response.json().catch(() => null)) as HealthResponse | null;
  if (!response.ok) {
    const msg =
      data?.error ||
      `Backend health check returned HTTP ${response.status}.`;
    throw new ApiClientError(msg, "BACKEND_UNAVAILABLE", response.status);
  }

  if (!data || typeof data.model_loaded !== "boolean") {
    throw new ApiClientError(
      "Received invalid health response from backend.",
      "INVALID_HEALTH_RESPONSE",
      response.status
    );
  }

  return data;
}

export async function predictWasteImage(
  file: File,
  signal?: AbortSignal
): Promise<PredictionResponse> {
  const validationError = validateSelectedImageFile(file);
  if (validationError) {
    const code =
      file.size === 0
        ? "EMPTY_UPLOAD"
        : file.size > MAX_UPLOAD_BYTES
          ? "UPLOAD_TOO_LARGE"
          : "INVALID_FILE";
    throw new ApiClientError(validationError, code);
  }

  const baseUrl = getApiBaseUrl();
  const formData = new FormData();
  formData.append("file", file, file.name);

  let response: Response;
  try {
    response = await fetch(`${baseUrl}/predict`, {
      method: "POST",
      headers: { Accept: "application/json" },
      body: formData,
      signal,
    });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new ApiClientError("Prediction request was cancelled.", "REQUEST_ABORTED");
    }
    throw new ApiClientError(
      `Cannot reach the SmartWaste AI backend at ${baseUrl}. Ensure FastAPI is running.`,
      "BACKEND_UNAVAILABLE"
    );
  }

  if (!response.ok) {
    throw await parseErrorResponse(response);
  }

  const body = (await response.json()) as PredictionResponse;
  if (
    !body ||
    typeof body.predicted_category !== "string" ||
    typeof body.confidence !== "number" ||
    !body.class_probabilities ||
    typeof body.inference_time_ms !== "number"
  ) {
    throw new ApiClientError(
      "Backend returned a malformed prediction payload.",
      "INVALID_PREDICTION_RESPONSE",
      response.status
    );
  }

  return body;
}
