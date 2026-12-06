`timescale 1ns/1ps

module fixed_dense_network_controller_tb;

    logic clk = 0;
    always #5 clk = ~clk;

    logic reset = 1;
    logic start = 0;

    logic input_load_valid = 0;
    logic [7:0] input_load_address = 0;
    logic signed [11:0] input_load_value = 0;
    wire input_load_ready;

    logic parameter_load_valid = 0;
    logic [1:0] parameter_load_layer = 0;
    logic parameter_load_is_bias = 0;
    logic [14:0] parameter_load_address = 0;
    logic signed [31:0] parameter_load_value = 0;
    wire parameter_load_ready;

    logic [3:0] output_read_address = 0;
    wire signed [11:0] output_read_value;

    wire busy;
    wire done;
    wire accumulator_saturated;
    wire output_saturated;
    wire [2:0] layer_accumulator_saturated;
    wire [2:0] layer_output_saturated;

    fixed_dense_network dut (
        .clk(clk),
        .reset(reset),
        .start(start),

        .input_load_valid(input_load_valid),
        .input_load_address(input_load_address),
        .input_load_value(input_load_value),
        .input_load_ready(input_load_ready),

        .parameter_load_valid(parameter_load_valid),
        .parameter_load_layer(parameter_load_layer),
        .parameter_load_is_bias(parameter_load_is_bias),
        .parameter_load_address(parameter_load_address),
        .parameter_load_value(parameter_load_value),
        .parameter_load_ready(parameter_load_ready),

        .output_read_address(output_read_address),
        .output_read_value(output_read_value),

        .busy(busy),
        .done(done),
        .accumulator_saturated(accumulator_saturated),
        .output_saturated(output_saturated),
        .layer_accumulator_saturated(layer_accumulator_saturated),
        .layer_output_saturated(layer_output_saturated)
    );

    integer file_handle;
    integer read_count;
    integer sample_count;
    integer dim0, dim1, dim2, dim3;
    integer value;
    integer discard;
    integer i;
    integer sample_index;
    integer timeout_count;

    integer expected_logits [0:9];
    integer expected_acc [0:2];
    integer expected_out [0:2];

    task automatic load_parameter(
        input integer layer,
        input integer is_bias,
        input integer address,
        input integer data
    );
        begin
            @(negedge clk);

            if (parameter_load_ready !== 1'b1)
                $fatal(1, "Parameter interface not ready");

            parameter_load_layer = layer;
            parameter_load_is_bias = is_bias;
            parameter_load_address = address;
            parameter_load_value = data;
            parameter_load_valid = 1;

            @(posedge clk);
            #1;
            parameter_load_valid = 0;
        end
    endtask

    task automatic load_input(
        input integer address,
        input integer data
    );
        begin
            @(negedge clk);

            if (input_load_ready !== 1'b1)
                $fatal(1, "Input interface not ready");

            input_load_address = address;
            input_load_value = data;
            input_load_valid = 1;

            @(posedge clk);
            #1;
            input_load_valid = 0;
        end
    endtask

    task automatic run_network;
        begin
            @(negedge clk);
            start = 1;

            @(posedge clk);
            #1;
            start = 0;

            if (busy !== 1'b1)
                $fatal(1, "Network did not start");

            timeout_count = 0;

            while (done !== 1'b1 &&
                   timeout_count < 1000000) begin
                @(posedge clk);
                #1;
                timeout_count = timeout_count + 1;
            end

            if (done !== 1'b1)
                $fatal(1, "Network inference timed out");

            if (busy !== 1'b0)
                $fatal(1, "Network still busy after completion");
        end
    endtask

    task automatic read_logit(
        input integer address,
        output integer data
    );
        begin
            @(negedge clk);
            output_read_address = address;

            @(posedge clk);
            #1;
            data = $signed(output_read_value);
        end
    endtask

    initial begin
        #500000000;
        $fatal(1, "Controller testbench timed out");
    end

    initial begin

        // Reset the controller and all three internal layers.
        repeat (3) @(posedge clk);
        @(negedge clk);
        reset = 0;

        // Open the full-network Python reference file.
        file_handle = $fopen(
            "build/sim/full-network-model-vectors.txt", "r"
        );

        if (file_handle == 0)
            $fatal(1, "Cannot open full-network vectors");

        read_count = $fscanf(
            file_handle, "%d %d %d %d %d",
            sample_count, dim0, dim1, dim2, dim3
        );

        if (read_count != 5)
            $fatal(1, "Invalid vector header");

        if (dim0 != 256 || dim1 != 128 ||
            dim2 != 64 || dim3 != 10)
            $fatal(1, "Unexpected network dimensions");

        // Load layer 1 weights.
        for (i = 0; i < 32768; i = i + 1) begin
            read_count = $fscanf(file_handle, "%d", value);
            if (read_count != 1)
                $fatal(1, "Missing layer 1 weight");
            load_parameter(0, 0, i, value);
        end

        // Load layer 2 weights.
        for (i = 0; i < 8192; i = i + 1) begin
            read_count = $fscanf(file_handle, "%d", value);
            if (read_count != 1)
                $fatal(1, "Missing layer 2 weight");
            load_parameter(1, 0, i, value);
        end

        // Load layer 3 weights.
        for (i = 0; i < 640; i = i + 1) begin
            read_count = $fscanf(file_handle, "%d", value);
            if (read_count != 1)
                $fatal(1, "Missing layer 3 weight");
            load_parameter(2, 0, i, value);
        end

        // Load all trained biases.
        for (i = 0; i < 128; i = i + 1) begin
            read_count = $fscanf(file_handle, "%d", value);
            if (read_count != 1)
                $fatal(1, "Missing layer 1 bias");
            load_parameter(0, 1, i, value);
        end

        for (i = 0; i < 64; i = i + 1) begin
            read_count = $fscanf(file_handle, "%d", value);
            if (read_count != 1)
                $fatal(1, "Missing layer 2 bias");
            load_parameter(1, 1, i, value);
        end

        for (i = 0; i < 10; i = i + 1) begin
            read_count = $fscanf(file_handle, "%d", value);
            if (read_count != 1)
                $fatal(1, "Missing layer 3 bias");
            load_parameter(2, 1, i, value);
        end

        $display("Loaded all trained network parameters");

        // Run every validation sample through the controller.
        for (sample_index = 0;
             sample_index < sample_count;
             sample_index = sample_index + 1) begin

            // Load the original 256-value input.
            for (i = 0; i < 256; i = i + 1) begin
                read_count = $fscanf(file_handle, "%d", value);
                if (read_count != 1)
                    $fatal(1, "Missing sample input");
                load_input(i, value);
            end

            // Skip layer 1 expected outputs; retain its flags.
            for (i = 0; i < 128; i = i + 1) begin
                read_count = $fscanf(file_handle, "%d", discard);
                if (read_count != 1)
                    $fatal(1, "Missing layer 1 reference");
            end

            read_count = $fscanf(file_handle, "%d", expected_acc[0]);
            if (read_count != 1)
                $fatal(1, "Missing layer 1 accumulator flag");

            read_count = $fscanf(file_handle, "%d", expected_out[0]);
            if (read_count != 1)
                $fatal(1, "Missing layer 1 output flag");

            // Skip layer 2 expected outputs; retain its flags.
            for (i = 0; i < 64; i = i + 1) begin
                read_count = $fscanf(file_handle, "%d", discard);
                if (read_count != 1)
                    $fatal(1, "Missing layer 2 reference");
            end

            read_count = $fscanf(file_handle, "%d", expected_acc[1]);
            if (read_count != 1)
                $fatal(1, "Missing layer 2 accumulator flag");

            read_count = $fscanf(file_handle, "%d", expected_out[1]);
            if (read_count != 1)
                $fatal(1, "Missing layer 2 output flag");

            // Read the ten final expected logits.
            for (i = 0; i < 10; i = i + 1) begin
                read_count = $fscanf(
                    file_handle, "%d", expected_logits[i]
                );
                if (read_count != 1)
                    $fatal(1, "Missing final logit");
            end

            read_count = $fscanf(file_handle, "%d", expected_acc[2]);
            if (read_count != 1)
                $fatal(1, "Missing layer 3 accumulator flag");

            read_count = $fscanf(file_handle, "%d", expected_out[2]);
            if (read_count != 1)
                $fatal(1, "Missing layer 3 output flag");

            // The controller executes all three layers internally.
            run_network();

            // Check saturation flags from each hardware layer.
            for (i = 0; i < 3; i = i + 1) begin
                if (layer_accumulator_saturated[i] !==
                    (expected_acc[i] != 0))
                    $fatal(1,
                        "Sample %0d layer %0d accumulator flag mismatch",
                        sample_index, i + 1);

                if (layer_output_saturated[i] !==
                    (expected_out[i] != 0))
                    $fatal(1,
                        "Sample %0d layer %0d output flag mismatch",
                        sample_index, i + 1);
            end

            // Compare all ten final logits.
            for (i = 0; i < 10; i = i + 1) begin
                read_logit(i, value);

                if (value !== expected_logits[i])
                    $fatal(1,
                        "Sample %0d logit %0d: expected %0d, got %0d",
                        sample_index, i, expected_logits[i], value);
            end

            $display(
                "PASS: Controller sample %0d/%0d, all 10 logits matched",
                sample_index + 1, sample_count
            );
        end

        $fclose(file_handle);

        $display("PASS: Controller completed all three layers internally");
        $display("PASS: All final logits matched Python");
        $display("PASS: All per-layer saturation flags matched");

        $finish;
    end

endmodule
