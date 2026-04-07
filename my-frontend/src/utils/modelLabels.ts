type ModelPresentation = {
  label: string;
  description?: string;
};

const MODEL_LABELS: Record<string, ModelPresentation> = {
  alzheimer_mri_4_classes_dataset: {
    label: "MRI Classification Model",
    description:
      "Analyzes uploaded brain scan images using a multiclass MRI model.",
  },
  alzheimer_s_disease_dataset: {
    label: "Clinical Risk Model",
    description:
      "Evaluates structured clinical and health-related factors from tabular input.",
  },
  alzheimer_s_disease_multiclass_images_dataset: {
    label: "Brain Scan Analysis Model",
    description:
      "Processes uploaded brain scan images using a multiclass image model.",
  },
  alzheimers_prediction_dataset_global: {
    label: "Global Patient Factors Model",
    description:
      "Evaluates broader patient lifestyle and demographic risk factors from tabular input.",
  },
};

export function getModelPresentation(
  modelSlug?: string,
  modelName?: string
): ModelPresentation {
  const normalizedSlug = (modelSlug ?? "").trim();
  const normalizedName = (modelName ?? "")
    .replace(/\.(pkl|joblib|pt|pth)$/i, "")
    .trim();

  if (normalizedSlug && MODEL_LABELS[normalizedSlug]) {
    return MODEL_LABELS[normalizedSlug];
  }

  if (normalizedName && MODEL_LABELS[normalizedName]) {
    return MODEL_LABELS[normalizedName];
  }

  return {
    label: modelName ?? modelSlug ?? "Unknown Model",
    description: "Model output returned by the backend.",
  };
}