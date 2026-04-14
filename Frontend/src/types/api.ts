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
  confidence?: number | null;
  alzheimers_yes_no?: string;
};

export type ApiResponse = {
  person_id: string;
  diagnosis: Diagnosis;
  model_predictions: ModelPrediction[];
  explanatory_images: Record<string, string>;
};

export type SelectedImage = {
  key: string;
  url: string;
  warnings?: string[];
};