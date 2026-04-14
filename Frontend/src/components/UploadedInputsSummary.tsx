type UploadedImageItem = {
  name: string;
  previewUrl?: string;
  warnings?: string[];
};

type UploadedInputsSummaryProps = {
  csvFileNames: string[];
  uploadedImages: UploadedImageItem[];
  onPreviewImage: (key: string, url: string, warnings?: string[]) => void;
};

function UploadedInputsSummary({
  csvFileNames,
  uploadedImages,
  onPreviewImage,
}: UploadedInputsSummaryProps) {
  const hasAnyInputs = csvFileNames.length > 0 || uploadedImages.length > 0;

  return (
    <div className="rounded-3xl bg-white p-6 shadow-sm ring-1 ring-slate-200">
      <div>
        <h3 className="text-lg font-semibold text-slate-900">
          Uploaded Inputs Summary
        </h3>
        <p className="mt-1 text-sm text-slate-600">
          These are the files included in this request. They are shown for
          review only and are not separate per-file inference results.
        </p>
      </div>

      {!hasAnyInputs ? (
        <div className="mt-6 rounded-2xl bg-slate-50 p-6 text-sm text-slate-600">
          No uploaded file summary is available for this run.
        </div>
      ) : (
        <div className="mt-6 space-y-6">
          <div>
            <h4 className="text-sm font-semibold uppercase tracking-wide text-slate-500">
              CSV Inputs
            </h4>

            {csvFileNames.length === 0 ? (
              <p className="mt-3 text-sm text-slate-600">
                No CSV files were included.
              </p>
            ) : (
              <div className="mt-3 grid gap-3 sm:grid-cols-2">
                {csvFileNames.map((name) => (
                  <div
                    key={name}
                    className="rounded-2xl border border-slate-200 bg-slate-50 px-4 py-4"
                  >
                    <div className="flex items-center gap-3">
                      <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-slate-900 text-sm font-bold text-white">
                        CSV
                      </div>
                      <div className="min-w-0">
                        <p className="truncate text-sm font-semibold text-slate-900">
                          {name}
                        </p>
                        <p className="mt-1 text-xs text-slate-500">
                          Included in this request
                        </p>
                      </div>
                    </div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div>
            <h4 className="text-sm font-semibold uppercase tracking-wide text-slate-500">
              Image Inputs
            </h4>

            {uploadedImages.length === 0 ? (
              <p className="mt-3 text-sm text-slate-600">
                No image files were included.
              </p>
            ) : (
              <div className="mt-3 grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
                {uploadedImages.map((image, index) => {
                  const hasWarnings =
                    !!image.warnings && image.warnings.length > 0;

                  return (
                    <div
                      key={`${image.name}-${index}`}
                      className="overflow-hidden rounded-2xl border border-slate-200 bg-slate-50"
                    >
                      <div className="relative">
                        {image.previewUrl ? (
                          <button
                            type="button"
                            onClick={() =>
                              onPreviewImage(
                                image.name,
                                image.previewUrl!,
                                image.warnings
                              )
                            }
                            className="block w-full"
                          >
                            <img
                              src={image.previewUrl}
                              alt={image.name}
                              className="h-40 w-full object-cover"
                            />
                          </button>
                        ) : (
                          <div className="flex h-40 items-center justify-center bg-slate-100 px-4 text-center text-sm text-slate-500">
                            Preview not available
                          </div>
                        )}

                        {hasWarnings && (
                          <div className="absolute right-2 top-2 flex h-7 w-7 items-center justify-center rounded-full bg-amber-500 text-sm font-bold text-white shadow-md ring-2 ring-white">
                            !
                          </div>
                        )}
                      </div>

                      <div className="border-t border-slate-200 bg-white px-4 py-3">
                        <div className="flex items-center justify-between gap-2">
                          <p className="truncate text-sm font-semibold text-slate-900">
                            {image.name}
                          </p>

                          {hasWarnings && (
                            <span className="shrink-0 rounded-full bg-amber-100 px-2 py-1 text-[10px] font-semibold uppercase tracking-wide text-amber-700">
                              Warning
                            </span>
                          )}
                        </div>

                        <p className="mt-1 text-xs text-slate-500">
                          Included in this request
                        </p>
                      </div>
                    </div>
                  );
                })}
              </div>
            )}
          </div>
        </div>
      )}
    </div>
  );
}

export default UploadedInputsSummary;