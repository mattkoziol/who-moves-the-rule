# EPA rules proposed (and commented on) in 2023 and finalized in 2024.
# Comments count when received from 30 days before the proposal's publication until the final rule's publication.
RULES = {
    "pfas": {"name": "PFAS drinking water", "docket": "EPA-HQ-OW-2022-0114", "proposed": "2023-05471",
             "final": "2024-07773", "proposed_date": "2023-03-29", "final_date": "2024-04-26",
             "cfr": r"14[12]\.(?:\d{1,3}|XX)"},
    "vehicles": {"name": "Vehicle multi-pollutant standards", "docket": "EPA-HQ-OAR-2022-0829", "proposed": "2023-07974",
                 "final": "2024-06214", "proposed_date": "2023-05-05", "final_date": "2024-04-18",
                 "cfr": r"(?:86|600|1036|1037|1066)\.\d{1,4}(?:-\d{2})?"},
    "trucks": {"name": "Heavy-duty truck greenhouse gases (Phase 3)", "docket": "EPA-HQ-OAR-2022-0985",
               "proposed": "2023-07955", "final": "2024-06809", "proposed_date": "2023-04-27", "final_date": "2024-04-22",
               "cfr": r"(?:86|1036|1037|1039|1054|1065|1074)\.\d{1,4}"},
    "coal_ash": {"name": "Coal ash (legacy CCR surface impoundments)", "docket": "EPA-HQ-OLEM-2020-0107",
                 "proposed": "2023-10048", "final": "2024-09157", "proposed_date": "2023-05-18", "final_date": "2024-05-08",
                 "cfr": r"257\.\d{1,3}"},
    "methylene_chloride": {"name": "Methylene chloride (TSCA)", "docket": "EPA-HQ-OPPT-2020-0465",
                           "proposed": "2023-09184", "final": "2024-09606", "proposed_date": "2023-05-03",
                           "final_date": "2024-05-08", "cfr": r"751\.\d{1,3}"},
}
