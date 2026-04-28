import type { ApiResponse } from "../../types/api";
import type { RunHistoryItem } from "../../types/history";

export const sampleApiResponse: ApiResponse = {
  person_id: "person-123",
  diagnosis: {
    alzheimers_yes_no: "Yes",
    alzheimers_binary: 1,
    source: "ensemble.majority_vote",
  },
  model_predictions: [
    {
      model_slug: "alzheimer_mri_4_classes_dataset",
      model_name: "alzheimer_mri_4_classes_dataset.pkl",
      model_type: "image",
      pred_label: "Mild",
      confidence: 0.8123,
      alzheimers_yes_no: "Yes",
    },
  ],
  csv_model_trace: [
    {
      input_csv: "https://example.com/uploads/clinical.csv",
      predictions: [
        {
          model_slug: "alzheimer_s_disease_dataset",
          model_name: "alzheimer_s_disease_dataset.pkl",
          pred_label: 1,
          pred_class: "1",
          true_label: 1,
          confidence: 0.9123,
          correct: 1,
          alzheimers_yes_no: "yes",
        },
      ],
    },
  ],
  image_model_trace: [
    {
      input_image: "https://example.com/uploads/scan.png",
      predictions: [
        {
          model_slug: "alzheimer_mri_4_classes_dataset",
          model_name: "alzheimer_mri_4_classes_dataset.pt",
          pred_label: 1,
          pred_class: "MildDemented",
          confidence: 0.8123,
          alzheimers_yes_no: "Yes",
        },
      ],
    },
  ],
  explanatory_images: {
    bn_overlay_png: "https://example.com/overlay.png",
  },
};

export const sampleHistoryItem: RunHistoryItem = {
  id: "run-1",
  createdAt: "2026-04-10T15:20:30.000Z",
  personIdInput: "entered-person",
  csvFileNames: ["clinical.csv"],
  imageFileNames: ["scan.png"],
  result: sampleApiResponse,
};

