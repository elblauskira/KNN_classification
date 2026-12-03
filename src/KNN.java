import java.io.BufferedReader;
import java.io.FileReader;
import java.io.IOException;
import java.util.*;

public class KNN {
    static class DataPoint {
        double[] features;
        int label;

        public DataPoint(double[] features, int label) {
            this.features = features;
            this.label = label;
        }
    }

    public static void main(String[] args) {
        String trainFile = "iris_train.csv";
        String testFile = "iris_test.csv";

        Scanner scan = new Scanner(System.in);
        System.out.print("Enter the value of \"k\": ");
        int k = scan.nextInt();

        List<DataPoint> trainData = loadData(trainFile);
        List<DataPoint> testData = loadData(testFile);

        if (trainData.isEmpty() || testData.isEmpty()) {
            System.out.println("Failed to load data. Please check your CSV file paths.");
            return;
        }

        System.out.print("Please enter \"0\" if you want to provide the vector, or \"1\" if you want to process the test file: ");
        int choice = scan.nextInt();

        switch (choice) {
            case 0 -> {
                System.out.print("Please enter the vector you would like to train: ");
                String vectorString = scan.next();
                vectorString += ",";
                vectorString = vectorString.strip();
                String[] values = vectorString.split(",");
                double[] vector = new double[4];
                for (int i = 0; i < 4; i++) {
                    vector[i] = Double.parseDouble(values[i]);
                }
                int predictedLabel = classify(trainData, vector, k);
                System.out.println("The predicted label is " + predictedLabel);
            }
            case 1 -> {
                int correctPredictions = 0;

                for (DataPoint testPoint : testData) {
                    int predictedLabel = classify(trainData, testPoint.features, k);
                    if (predictedLabel == testPoint.label) {
                        correctPredictions++;
                    }
                }

                double accuracy = (double) correctPredictions / testData.size() * 100;
                System.out.printf("Test Set Accuracy: %.2f%%\n", accuracy);
            }
            default -> {
                System.out.println("Invalid choice.");
            }
        }

    }

    private static List<DataPoint> loadData(String filename) {
        List<DataPoint> dataset = new ArrayList<>();
        try (BufferedReader br = new BufferedReader(new FileReader(filename))) {
            String line;
            while ((line = br.readLine()) != null) {
                if (line.trim().isEmpty()) continue;

                String[] values = line.split(",");
                double[] features = new double[4];

                for (int i = 0; i < 4; i++) {
                    features[i] = Double.parseDouble(values[i]);
                }

                int label = Integer.parseInt(values[4]);
                dataset.add(new DataPoint(features, label));
            }
        } catch (IOException | NumberFormatException e) {
            System.out.println("Error reading file " + filename + ": " + e.getMessage());
        }
        return dataset;
    }

    private static int classify(List<DataPoint> trainData, double[] testFeatures, int k) {
        int n = trainData.size();
        double[] distances = new double[n];

        for (int i = 0; i < n; i++) {
            distances[i] = euclideanDistance(trainData.get(i).features, testFeatures);
        }

        int[] nearestLabels = new int[k];

        for (int step = 0; step < k; step++) {
            double minDistance = Double.MAX_VALUE;
            int minIndex = -1;

            for (int i = 0; i < n; i++) {
                if (distances[i] < minDistance) {
                    minDistance = distances[i];
                    minIndex = i;
                }
            }

            nearestLabels[step] = trainData.get(minIndex).label;

            distances[minIndex] = Double.MAX_VALUE;
        }

        int bestLabel = getBestLabel(nearestLabels);

        return bestLabel;
    }

    private static int getBestLabel(int[] nearestLabels) {
        Map<Integer, Integer> voteCounts = new HashMap<>();

        for (int i = 0; i < nearestLabels.length; i++) {
            int label = nearestLabels[i];
            voteCounts.put(label, voteCounts.getOrDefault(label, 0) + 1);
        }

        int bestLabel = -1;
        int maxVotes = -1;

        for (Map.Entry<Integer, Integer> entry : voteCounts.entrySet()) {
            if (entry.getValue() > maxVotes) {
                maxVotes = entry.getValue();
                bestLabel = entry.getKey();
            }
        }
        return bestLabel;
    }

    private static double euclideanDistance(double[] features1, double[] features2) {
        double sum = 0.0;
        for (int i = 0; i < features1.length; i++) {
            sum += Math.pow(features1[i] - features2[i], 2);
        }
        return Math.sqrt(sum);
    }
}

