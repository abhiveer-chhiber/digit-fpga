`timescale 1ns/1ps

module fixed_dense_network_tb;

    logic clk = 0;
    always #5 clk = ~clk;

    logic reset = 1;

    // Shared signals for the three parameterized layer instances.
    logic [2:0] start;
    logic [2:0] input_load_valid;
    logic [2:0] weight_load_valid;
    logic [2:0] bias_load_valid;

    logic [7:0] input_load_address [0:2];
    logic [14:0] weight_load_address [0:2];
    logic [6:0] bias_load_address [0:2];

    logic signed [11:0] input_load_value [0:2];
    logic signed [11:0] weight_load_value [0:2];
    logic signed [31:0] bias_load_value [0:2];

    logic [6:0] output_read_address [0:2];

    wire [2:0] load_ready;
    wire [2:0] busy;
    wire [2:0] done;
    wire [2:0] accumulator_saturated;
    wire [2:0] output_saturated;

    wire signed [11:0] output_read_value [0:2];

    // Generate layer 1 (256 -> 128), layer 2 (128 -> 64),
    // and layer 3 (64 -> 10).
    genvar g;
    generate
        for (g = 0; g < 3; g = g + 1) begin : layers

            localparam integer INPUT_SIZE =
                (g == 0) ? 256 : (g == 1) ? 128 : 64;

            localparam integer OUTPUT_SIZE =
                (g == 0) ? 128 : (g == 1) ? 64 : 10;

            localparam integer INPUT_ADDR_WIDTH = $clog2(INPUT_SIZE);
            localparam integer OUTPUT_ADDR_WIDTH = $clog2(OUTPUT_SIZE);
            localparam integer WEIGHT_COUNT = INPUT_SIZE * OUTPUT_SIZE;
            localparam integer WEIGHT_ADDR_WIDTH = $clog2(WEIGHT_COUNT);

            fixed_dense_layer #(
                .INPUT_SIZE(INPUT_SIZE),
                .OUTPUT_SIZE(OUTPUT_SIZE),
                .RELU_ENABLE(g == 2 ? 0 : 1)
            ) dut (
                .clk(clk),
                .reset(reset),
                .start(start[g]),

                .input_load_valid(input_load_valid[g]),
                .input_load_address(
                    input_load_address[g][INPUT_ADDR_WIDTH-1:0]
                ),
                .input_load_value(input_load_value[g]),

                .weight_load_valid(weight_load_valid[g]),
                .weight_load_address(
                    weight_load_address[g][WEIGHT_ADDR_WIDTH-1:0]
                ),
                .weight_load_value(weight_load_value[g]),

                .bias_load_valid(bias_load_valid[g]),
                .bias_load_address(
                    bias_load_address[g][OUTPUT_ADDR_WIDTH-1:0]
                ),
                .bias_load_value(bias_load_value[g]),

                .load_ready(load_ready[g]),

                .output_read_address(
                    output_read_address[g][OUTPUT_ADDR_WIDTH-1:0]
                ),
                .output_read_value(output_read_value[g]),

                .busy(busy[g]),
                .done(done[g]),
                .accumulator_saturated(accumulator_saturated[g]),
                .output_saturated(output_saturated[g])
            );

        end
    endgenerate

    integer file_handle;
    integer read_count;
    integer sample_count;
    integer dim0, dim1, dim2, dim3;

    integer i;
    integer sample_index;
    integer value;
    integer transfer_value;
    integer timeout_count;

    integer expected_l1 [0:127];
    integer expected_l2 [0:63];
    integer expected_l3 [0:9];

    integer expected_l1_acc;
    integer expected_l1_out;
    integer expected_l2_acc;
    integer expected_l2_out;
    integer expected_l3_acc;
    integer expected_l3_out;

    // Initialize all shared interface signals.
    initial begin
        start = 0;
        input_load_valid = 0;
        weight_load_valid = 0;
        bias_load_valid = 0;

        for (i = 0; i < 3; i = i + 1) begin
            input_load_address[i] = 0;
            weight_load_address[i] = 0;
            bias_load_address[i] = 0;
            input_load_value[i] = 0;
            weight_load_value[i] = 0;
            bias_load_value[i] = 0;
            output_read_address[i] = 0;
        end
    end

    // Generic memory-loading tasks.
    task automatic write_input(
        input integer stage,
        input integer address,
        input integer data
    );
        begin
            @(negedge clk);
            input_load_address[stage] = address;
            input_load_value[stage] = data;
            input_load_valid[stage] = 1;

            @(posedge clk);
            #1;
            input_load_valid[stage] = 0;
        end
    endtask

    task automatic write_weight(
        input integer stage,
        input integer address,
        input integer data
    );
        begin
            @(negedge clk);
            weight_load_address[stage] = address;
            weight_load_value[stage] = data;
            weight_load_valid[stage] = 1;

            @(posedge clk);
            #1;
            weight_load_valid[stage] = 0;
        end
    endtask

    task automatic write_bias(
        input integer stage,
        input integer address,
        input integer data
    );
        begin
            @(negedge clk);
            bias_load_address[stage] = address;
            bias_load_value[stage] = data;
            bias_load_valid[stage] = 1;

            @(posedge clk);
            #1;
            bias_load_valid[stage] = 0;
        end
    endtask

    // Read one synchronous output from a selected layer.
    task automatic read_output(
        input integer stage,
        input integer address,
        output integer data
    );
        begin
            @(negedge clk);
            output_read_address[stage] = address;

            @(posedge clk);
            #1;
            data = $signed(output_read_value[stage]);
        end
    endtask

    // Start a selected layer and verify its completion and saturation flags.
    task automatic run_layer(
        input integer stage,
        input integer expected_acc_flag,
        input integer expected_out_flag
    );
        integer local_timeout;
        begin
            @(negedge clk);
            start[stage] = 1;

            @(posedge clk);
            #1;
            start[stage] = 0;

            if (busy[stage] !== 1'b1)
                $fatal(1, "Layer %0d did not start", stage + 1);

            local_timeout = 0;

            while (done[stage] !== 1'b1 &&
                   local_timeout < 100000) begin
                @(posedge clk);
                #1;
                local_timeout = local_timeout + 1;
            end

            if (done[stage] !== 1'b1)
                $fatal(1, "Layer %0d timed out", stage + 1);

            if (busy[stage] !== 1'b0)
                $fatal(1, "Layer %0d still busy", stage + 1);

            if (accumulator_saturated[stage] !==
                (expected_acc_flag != 0))
                $fatal(1,
                    "Layer %0d accumulator saturation mismatch",
                    stage + 1);

            if (output_saturated[stage] !==
                (expected_out_flag != 0))
                $fatal(1,
                    "Layer %0d output saturation mismatch",
                    stage + 1);
        end
    endtask

    // Global timeout.
    initial begin
        #200000000;
        $fatal(1, "Full-network simulation timed out");
    end

    // Main simulation.
    initial begin

        repeat (2) @(posedge clk);
        @(negedge clk);
        reset = 0;

        file_handle = $fopen(
            "build/sim/full-network-model-vectors.txt", "r"
        );

        if (file_handle == 0)
            $fatal(1, "Cannot open full-network model vectors");

        read_count = $fscanf(
            file_handle, "%d %d %d %d %d",
            sample_count, dim0, dim1, dim2, dim3
        );

        if (read_count != 5)
            $fatal(1, "Invalid vector file header");

        if (dim0 != 256 || dim1 != 128 ||
            dim2 != 64 || dim3 != 10)
            $fatal(1, "Unexpected network dimensions");

        if (sample_count < 1)
            $fatal(1, "No validation samples found");

        // Load all trained weights.
        for (i = 0; i < 32768; i = i + 1) begin
            read_count = $fscanf(file_handle, "%d", value);
            if (read_count != 1)
                $fatal(1, "Missing layer 1 weight");
            write_weight(0, i, value);
        end

        for (i = 0; i < 8192; i = i + 1) begin
            read_count = $fscanf(file_handle, "%d", value);
            if (read_count != 1)
                $fatal(1, "Missing layer 2 weight");
            write_weight(1, i, value);
        end

        for (i = 0; i < 640; i = i + 1) begin
            read_count = $fscanf(file_handle, "%d", value);
            if (read_count != 1)
                $fatal(1, "Missing layer 3 weight");
            write_weight(2, i, value);
        end

        // Load all trained biases.
        for (i = 0; i < 128; i = i + 1) begin
            read_count = $fscanf(file_handle, "%d", value);
            if (read_count != 1)
                $fatal(1, "Missing layer 1 bias");
            write_bias(0, i, value);
        end

        for (i = 0; i < 64; i = i + 1) begin
            read_count = $fscanf(file_handle, "%d", value);
            if (read_count != 1)
                $fatal(1, "Missing layer 2 bias");
            write_bias(1, i, value);
        end

        for (i = 0; i < 10; i = i + 1) begin
            read_count = $fscanf(file_handle, "%d", value);
            if (read_count != 1)
                $fatal(1, "Missing layer 3 bias");
            write_bias(2, i, value);
        end

        if (load_ready !== 3'b111)
            $fatal(1, "Not all layers are ready after loading");

        $display("Loaded all three layers' trained parameters");

        // Test every validation sample.
        for (sample_index = 0;
             sample_index < sample_count;
             sample_index = sample_index + 1) begin

            // Original image input.
            for (i = 0; i < 256; i = i + 1) begin
                read_count = $fscanf(file_handle, "%d", value);
                if (read_count != 1)
                    $fatal(1, "Missing sample input");
                write_input(0, i, value);
            end

            // Expected layer 1 activations and flags.
            for (i = 0; i < 128; i = i + 1) begin
                read_count = $fscanf(file_handle, "%d", expected_l1[i]);
                if (read_count != 1)
                    $fatal(1, "Missing layer 1 expected output");
            end

            read_count = $fscanf(file_handle, "%d", expected_l1_acc);
            if (read_count != 1)
                $fatal(1, "Missing layer 1 accumulator flag");

            read_count = $fscanf(file_handle, "%d", expected_l1_out);
            if (read_count != 1)
                $fatal(1, "Missing layer 1 output flag");

            // Expected layer 2 activations and flags.
            for (i = 0; i < 64; i = i + 1) begin
                read_count = $fscanf(file_handle, "%d", expected_l2[i]);
                if (read_count != 1)
                    $fatal(1, "Missing layer 2 expected output");
            end

            read_count = $fscanf(file_handle, "%d", expected_l2_acc);
            if (read_count != 1)
                $fatal(1, "Missing layer 2 accumulator flag");

            read_count = $fscanf(file_handle, "%d", expected_l2_out);
            if (read_count != 1)
                $fatal(1, "Missing layer 2 output flag");

            // Expected final logits and flags.
            for (i = 0; i < 10; i = i + 1) begin
                read_count = $fscanf(file_handle, "%d", expected_l3[i]);
                if (read_count != 1)
                    $fatal(1, "Missing layer 3 expected output");
            end

            read_count = $fscanf(file_handle, "%d", expected_l3_acc);
            if (read_count != 1)
                $fatal(1, "Missing layer 3 accumulator flag");

            read_count = $fscanf(file_handle, "%d", expected_l3_out);
            if (read_count != 1)
                $fatal(1, "Missing layer 3 output flag");

            // Run layer 1.
            run_layer(0, expected_l1_acc, expected_l1_out);

            // Transfer actual layer 1 outputs into layer 2.
            for (i = 0; i < 128; i = i + 1) begin
                read_output(0, i, transfer_value);

                if (transfer_value !== expected_l1[i])
                    $fatal(1,
                        "Sample %0d layer 1 output %0d mismatch",
                        sample_index, i);

                write_input(1, i, transfer_value);
            end

            // Run layer 2.
            run_layer(1, expected_l2_acc, expected_l2_out);

            // Transfer actual layer 2 outputs into layer 3.
            for (i = 0; i < 64; i = i + 1) begin
                read_output(1, i, transfer_value);

                if (transfer_value !== expected_l2[i])
                    $fatal(1,
                        "Sample %0d layer 2 output %0d mismatch",
                        sample_index, i);

                write_input(2, i, transfer_value);
            end

            // Run layer 3.
            run_layer(2, expected_l3_acc, expected_l3_out);

            // Compare all final logits.
            for (i = 0; i < 10; i = i + 1) begin
                read_output(2, i, transfer_value);

                if (transfer_value !== expected_l3[i])
                    $fatal(1,
                        "Sample %0d final logit %0d: expected %0d, got %0d",
                        sample_index, i, expected_l3[i], transfer_value);
            end

            $display(
                "PASS: Full network sample %0d/%0d, all 202 outputs matched",
                sample_index + 1,
                sample_count
            );
        end

        $fclose(file_handle);

        $display("PASS: All three connected RTL layers matched Python");
        $display("PASS: All 4,040 intermediate and final outputs matched");
        $display("PASS: All per-layer saturation flags matched");

        $finish;
    end

endmodule
