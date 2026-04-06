import type { SelectedImage } from "../types/api";

type ImageModalProps = {
  selectedImage: SelectedImage | null;
  onClose: () => void;
  onDownload: (url: string, filename: string) => void;
};

function ImageModal({
  selectedImage,
  onClose,
  onDownload,
}: ImageModalProps) {
  if (!selectedImage) {
    return null;
  }

  const hasWarnings =
    !!selectedImage.warnings && selectedImage.warnings.length > 0;

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4">
      <div className="relative w-full max-w-5xl rounded-3xl bg-white p-4 shadow-2xl">
        <div className="mb-4 flex items-center justify-between gap-3">
          <div>
            <h4 className="text-lg font-semibold text-slate-900">
              {selectedImage.key}
            </h4>
            <p className="text-sm text-slate-500">Enlarged image preview</p>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={() =>
                onDownload(selectedImage.url, `${selectedImage.key}.png`)
              }
              className="rounded-2xl bg-slate-900 px-4 py-2 text-sm font-semibold text-white hover:bg-slate-800"
            >
              Download
            </button>
            <button
              type="button"
              onClick={onClose}
              className="rounded-2xl border border-slate-300 px-4 py-2 text-sm font-semibold text-slate-700 hover:bg-slate-100"
            >
              Close
            </button>
          </div>
        </div>

        {hasWarnings && (
          <div className="mb-4 rounded-2xl border border-amber-200 bg-amber-50 px-4 py-4">
            <p className="text-sm font-semibold text-amber-700">
              Suspicious upload warning
            </p>
            <ul className="mt-2 list-disc space-y-1 pl-5 text-sm text-amber-700">
              {selectedImage.warnings?.map((warning, index) => (
                <li key={`modal-warning-${index}`}>{warning}</li>
              ))}
            </ul>
            <p className="mt-3 text-sm text-amber-700">
              Please double-check that this is the intended brain scan / MRI-related input.
            </p>
          </div>
        )}

        <div className="max-h-[80vh] overflow-auto rounded-2xl bg-slate-100 p-3">
          <img
            src={selectedImage.url}
            alt={selectedImage.key}
            className="mx-auto w-full rounded-2xl border border-slate-200 bg-white object-contain"
          />
        </div>
      </div>
    </div>
  );
}

export default ImageModal;