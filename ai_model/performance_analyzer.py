
import os
import json
import statistics

RESULT_FOLDER = "results"
os.makedirs(RESULT_FOLDER, exist_ok=True)


# Sample performance data


performance_data = {
    "generation_times": [12.5, 10.8, 11.2, 13.1, 9.8],
    "memory_usage": [250, 230, 245, 260, 220],
    "file_sizes": [15.2, 14.8, 15.5, 16.0, 14.2]
}


def analyze_performance(data):

    analysis = {}

    for metric, values in data.items():

        analysis[metric] = {
            "average": round(statistics.mean(values), 2),
            "minimum": round(min(values), 2),
            "maximum": round(max(values), 2),
            "median": round(statistics.median(values), 2)
        }

    return analysis


def save_report(analysis):

    report_path = os.path.join(
        RESULT_FOLDER,
        "performance_analysis.json"
    )

    with open(report_path, "w") as file:
        json.dump(analysis, file, indent=4)

    print("Performance report saved:", report_path)


def display_results(analysis):

    print("\nWORLD FORGE PERFORMANCE ANALYSIS")
    print("=" * 40)

    for metric, values in analysis.items():

        print(f"\n{metric.upper()}")
        print("Average:", values["average"])
        print("Minimum:", values["minimum"])
        print("Maximum:", values["maximum"])
        print("Median:", values["median"])


if __name__ == "__main__":

    results = analyze_performance(performance_data)

    display_results(results)

    save_report(results)
