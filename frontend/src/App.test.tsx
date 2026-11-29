import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import App from "./App";
import { MAX_UPLOAD_BYTES, OPEN_WORLD_WARNING_TEXT } from "./api";

const HEALTH_OK_PAYLOAD = {
  status: "ok",
  model_loaded: true,
  device: "cpu",
  model_identifier: "introvoyz045/Trash-Net (frozen SigLIP) + five_class_head (best_epoch=29)",
  supported_classes: ["cardboard", "glass", "metal", "paper", "plastic"],
  closed_set_disclaimer: "Closed-set prediction among 5 classes.",
  error: null,
};

const PREDICT_OK_PAYLOAD = {
  predicted_category: "paper",
  confidence: 0.842,
  class_probabilities: {
    paper: 0.842,
    cardboard: 0.091,
    plastic: 0.041,
    metal: 0.018,
    glass: 0.008,
  },
  inference_time_ms: 412.5,
  model_identifier: "introvoyz045/Trash-Net (frozen SigLIP) + five_class_head (best_epoch=29)",
  is_low_confidence: false,
  warning: null,
  closed_set_disclaimer: "Closed-set prediction among 5 classes.",
};

describe("SmartWaste AI React Frontend", () => {
  const originalCreateObjectURL = URL.createObjectURL;
  const originalRevokeObjectURL = URL.revokeObjectURL;

  beforeEach(() => {
    URL.createObjectURL = vi.fn(() => "blob:mock-preview-url");
    URL.revokeObjectURL = vi.fn();
  });

  afterEach(() => {
    cleanup();
    vi.restoreAllMocks();
    URL.createObjectURL = originalCreateObjectURL;
    URL.revokeObjectURL = originalRevokeObjectURL;
  });

  it("renders title, open-world warning, and online backend status", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify(HEALTH_OK_PAYLOAD), { status: 200 })
    );

    render(<App />);
    expect(screen.getByRole("heading", { name: /SmartWaste AI/i })).toBeInTheDocument();
    expect(screen.getByText(OPEN_WORLD_WARNING_TEXT)).toBeInTheDocument();

    await waitFor(() => {
      expect(screen.getByText(/Backend Online \(CPU\)/i)).toBeInTheDocument();
    });
    expect(fetchMock).toHaveBeenCalledTimes(1);
  });

  it("handles file upload preview, loading state, and five-class prediction display", async () => {
    let resolvePredict!: (resp: Response) => void;
    const predictPromise = new Promise<Response>((resolve) => {
      resolvePredict = resolve;
    });

    const fetchMock = vi
      .spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(new Response(JSON.stringify(HEALTH_OK_PAYLOAD), { status: 200 }))
      .mockReturnValueOnce(predictPromise);

    const user = userEvent.setup();
    render(<App />);

    await waitFor(() => {
      expect(screen.getByText(/Backend Online/i)).toBeInTheDocument();
    });

    const file = new File([new Uint8Array([137, 80, 78, 71])], "sample.png", {
      type: "image/png",
    });
    const input = screen.getByTestId("file-input") as HTMLInputElement;
    await user.upload(input, file);

    expect(screen.getByAltText("Preview of sample.png")).toHaveAttribute(
      "src",
      "blob:mock-preview-url"
    );

    const predictBtn = screen.getByRole("button", { name: /Predict Material/i });
    await user.click(predictBtn);

    expect(screen.getByText(/Analyzing Image.../i)).toBeInTheDocument();
    expect(screen.getByText(/Running five-class SigLIP inference/i)).toBeInTheDocument();

    resolvePredict(new Response(JSON.stringify(PREDICT_OK_PAYLOAD), { status: 200 }));

    await waitFor(() => {
      expect(screen.getByTestId("prediction-results")).toBeInTheDocument();
    });

    expect(screen.getByText("84.2%")).toBeInTheDocument();
    expect(screen.getByText(/Latency: 412.5 ms/i)).toBeInTheDocument();
    expect(screen.getByText("84.20%")).toBeInTheDocument();
    expect(screen.getByText("9.10%")).toBeInTheDocument();
    expect(screen.getByText("4.10%")).toBeInTheDocument();
    expect(screen.getByText("1.80%")).toBeInTheDocument();
    expect(screen.getByText("0.80%")).toBeInTheDocument();
    expect(fetchMock).toHaveBeenCalledTimes(2);
  });

  it("rejects empty upload, unsupported extension, and oversized >10 MB file client-side", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify(HEALTH_OK_PAYLOAD), { status: 200 })
    );

    render(<App />);
    await waitFor(() => {
      expect(screen.getByText(/Backend Online/i)).toBeInTheDocument();
    });
    const input = screen.getByTestId("file-input") as HTMLInputElement;

    // 1. Empty upload (0 bytes)
    const emptyFile = new File([], "empty.jpg", { type: "image/jpeg" });
    fireEvent.change(input, { target: { files: [emptyFile] } });
    expect(screen.getByRole("alert")).toHaveTextContent(/empty/i);

    // 2. Unsupported extension
    const txtFile = new File(["hello"], "notes.txt", { type: "text/plain" });
    fireEvent.change(input, { target: { files: [txtFile] } });
    expect(screen.getByRole("alert")).toHaveTextContent(/Unsupported file extension/i);

    // 3. Oversized > 10 MB
    const bigFile = new File(["x"], "huge.jpg", { type: "image/jpeg" });
    Object.defineProperty(bigFile, "size", { value: MAX_UPLOAD_BYTES + 1024 });
    fireEvent.change(input, { target: { files: [bigFile] } });
    expect(screen.getByRole("alert")).toHaveTextContent(/10 MB/i);
  });

  it("supports drag-and-drop image upload preview", async () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify(HEALTH_OK_PAYLOAD), { status: 200 })
    );
    render(<App />);
    await waitFor(() => {
      expect(screen.getByText(/Backend Online/i)).toBeInTheDocument();
    });

    const dropzone = screen.getByTestId("upload-dropzone");
    const validPng = new File([new Uint8Array([137, 80, 78, 71])], "dropped.png", {
      type: "image/png",
    });
    fireEvent.drop(dropzone, { dataTransfer: { files: [validPng] } });
    expect(screen.getByAltText("Preview of dropped.png")).toBeInTheDocument();
  });

  it("displays clear errors when backend is unavailable or returns HTTP error", async () => {
    vi.spyOn(globalThis, "fetch")
      .mockRejectedValueOnce(new TypeError("Failed to fetch"))
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            error_code: "CORRUPT_IMAGE",
            detail: "Uploaded image file is corrupted or unreadable.",
          }),
          { status: 400 }
        )
      );

    const user = userEvent.setup();
    render(<App />);

    await waitFor(() => {
      expect(screen.getByText(/Backend Connection Issue:/i)).toBeInTheDocument();
    });

    const file = new File([new Uint8Array([1, 2, 3])], "broken.jpg", { type: "image/jpeg" });
    fireEvent.change(screen.getByTestId("file-input"), { target: { files: [file] } });
    await user.click(screen.getByRole("button", { name: /Predict Material/i }));

    await waitFor(() => {
      expect(screen.getByRole("alert")).toHaveTextContent(
        /Uploaded image file is corrupted or unreadable\./i
      );
    });
  });
});
