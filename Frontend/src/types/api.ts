export type Diagnosis = {
  alzheimers_yes_no: string | null;
  alzheimers_binary: number | null;
  source: string | null;
};

export type ModelPrediction = {
  model_slug?: string;
  model_name?: string;
  model_type?: string;
  pred_label?: string | number | null;
  pred_class?: string | null;
  confidence?: number | null;
  alzheimers_yes_no?: string;
  input_path?: string;
};

export type ImageTracePrediction = {
  model_slug?: string;
  model_name?: string;
  pred_label?: string | number | null;
  pred_class?: string | null;
  confidence?: number | null;
  alzheimers_yes_no?: string | null;
};

export type ImageModelTraceItem = {
  input_image: string;
  predictions: ImageTracePrediction[];
};

export type ApiResponse = {
  person_id: string;
  diagnosis: Diagnosis;
  model_predictions: ModelPrediction[];
  image_model_trace: ImageModelTraceItem[];
  explanatory_images: Record<string, string>;
};

export type SelectedImage = {
  key: string;
  url: string;
  warnings?: string[];
};
