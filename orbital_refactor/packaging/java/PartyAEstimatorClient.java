import java.io.File;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.Duration;
import java.util.List;
import java.util.UUID;
import java.util.concurrent.TimeUnit;

public final class PartyAEstimatorClient {
    private final Path executable;

    public PartyAEstimatorClient(Path executable) {
        this.executable = executable.toAbsolutePath();
    }

    public Path run(Path inputFile, Path outputRoot) throws Exception {
        Files.createDirectories(outputRoot);
        String runId = "run-" + UUID.randomUUID();
        Path outputDirectory = outputRoot.resolve(runId);
        Path logFile = outputRoot.resolve(runId + ".log");
        List<String> command = List.of(
                executable.toString(),
                inputFile.toAbsolutePath().toString(),
                "--output", outputDirectory.toAbsolutePath().toString(),
                "--scene-id", runId,
                "--topology", "ring",
                "--seed", "0",
                "--image-size", "17",
                "--image-output-stride", "60"
        );
        ProcessBuilder builder = new ProcessBuilder(command);
        builder.directory(new File(executable.getParent().toString()));
        builder.redirectErrorStream(true);
        builder.redirectOutput(logFile.toFile());
        Process process = builder.start();
        boolean finished = process.waitFor(
                Duration.ofMinutes(30).toSeconds(), TimeUnit.SECONDS
        );
        if (!finished) {
            process.destroyForcibly();
            throw new IllegalStateException("Estimator timeout; log=" + logFile);
        }
        if (process.exitValue() != 0) {
            String log = Files.readString(logFile, StandardCharsets.UTF_8);
            throw new IllegalStateException(
                    "Estimator failed with exit code " + process.exitValue()
                            + "; log=" + logFile + System.lineSeparator() + log
            );
        }
        Path summary = outputDirectory.resolve("summary.json");
        if (!Files.isRegularFile(summary)) {
            throw new IllegalStateException("Missing summary.json: " + summary);
        }
        return outputDirectory;
    }
}
