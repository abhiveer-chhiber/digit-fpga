
`timescale 1ns/1ps

module fixed_dense_layer2_model_tb;

    localparam integer INPUT_SIZE = 128;
    localparam integer OUTPUT_SIZE = 64;
    localparam integer WEIGHT_COUNT = INPUT_SIZE * OUTPUT_SIZE;

    logic clk = 0;
    always #5 clk = ~clk;

    logic reset = 1;
    logic start = 0;

    logic input_load_valid = 0;
    logic [6:0] input_load_address = 0;
    logic signed [11:0] input_load_value = 0;

    logic weight_load_valid = 0;
    logic [12:0] weight_load_address = 0;
    logic signed [11:0] weight_load_value = 0;

    logic bias_load_valid = 0;
    logic [5:0] bias_load_address = 0;
    logic signed [31:0] bias_load_value = 0;

    wire load_ready;

    logic [5:0] output_read_address = 0;
    wire signed [11:0] output_read_value;

    wire busy;
    wire done;
    wire accumulator_saturated;
    wire output_saturated;

    integer file_handle;
    integer read_count;
    integer sample_count;
    integer file_input_size;
    integer file_output_size;
    integer value;
    integer sample_index;
    integer input_index;
    integer output_index;
    integer timeout_count;
    integer expected_acc_flag;
    integer expected_output_flag;

    integer expected_outputs [0:OUTPUT_SIZE-1];

    fixed_dense_layer #(
        .INPUT_SIZE(INPUT_SIZE),
        .OUTPUT_SIZE(OUTPUT_SIZE),
        .RELU_ENABLE(1)
    ) dut (
        .clk(clk),
        .reset(reset),
        .start(start),

        .input_load_valid(input_load_valid),
        .input_load_address(input_load_address),
        .input_load_value(input_load_value),

        .weight_load_valid(weight_load_valid),
        .weight_load_address(weight_load_address),
        .weight_load_value(weight_load_value),

        .bias_load_valid(bias_load_valid),
        .bias_load_address(bias_load_address),
        .bias_load_value(bias_load_value),

        .load_ready(load_ready),

        .output_read_address(output_read_address),
        .output_read_value(output_read_value),

        .busy(busy),
        .done(done),
        .accumulator_saturated(accumulator_saturated),
        .output_saturated(output_saturated)
    );

    task automatic write_input(
        input integer address,
        input integer data
    );
        begin
            @(negedge clk);
            input_load_address = address;
            input_load_value = data;
            input_load_valid = 1;

            @(posedge clk);
            #1;
            input_load_valid = 0;
        end
    endtask

    task automatic write_weight(
        input integer address,
        input integer data
    );
        begin
            @(negedge clk);
            weight_load_address = address;
            weight_load_value = data;
            weight_load_valid = 1;

            @(posedge clk);
            #1;
            weight_load_valid = 0;
        end
    endtask

    task automatic write_bias(
        input integer address,
        input integer data
    );
        begin
            @(negedge clk);
            bias_load_address = address;
            bias_load_value = data;
            bias_load_valid = 1;

            @(posedge clk);
            #1;
            bias_load_valid = 0;
        end
    endtask

    initial begin
        #50000000;
        $fatal(1, "Simulation timed out");
    end

    initial begin

        // Reset the layer and its internal neuron.
        repeat (2) @(posedge clk);
        @(negedge clk);
        reset = 0;

        // Open the Python-generated reference vectors.
        file_handle = $fopen(
            "build/sim/dense-layer2-model-vectors.txt", "r"
        );

        if (file_handle == 0)
            $fatal(1, "Cannot open dense-layer model vectors");

        read_count = $fscanf(
            file_handle, "%d %d %d",
            sample_count, file_input_size, file_output_size
        );

        if (read_count != 3)
            $fatal(1, "Invalid vector file header");

        if (file_input_size != INPUT_SIZE ||
            file_output_size != OUTPUT_SIZE)
            $fatal(1, "Vector dimensions do not match the DUT");

        if (sample_count < 1)
            $fatal(1, "No validation samples found");

        // Load row-major trained weights.
        for (input_index = 0;
             input_index < WEIGHT_COUNT;
             input_index = input_index + 1) begin

            read_count = $fscanf(file_handle, "%d", value);

            if (read_count != 1)
                $fatal(1, "Missing weight %0d", input_index);

            write_weight(input_index, value);
        end

        // Load the trained biases.
        for (output_index = 0;
             output_index < OUTPUT_SIZE;
             output_index = output_index + 1) begin

            read_count = $fscanf(file_handle, "%d", value);

            if (read_count != 1)
                $fatal(1, "Missing bias %0d", output_index);

            write_bias(output_index, value);
        end

        if (load_ready !== 1)
            $fatal(1, "Layer is not ready after parameter loading");

        $display("Loaded %0d trained weights", WEIGHT_COUNT);
        $display("Loaded %0d trained biases", OUTPUT_SIZE);

        // Test every validation drawing.
        for (sample_index = 0;
             sample_index < sample_count;
             sample_index = sample_index + 1) begin

            // Load the input image.
            for (input_index = 0;
                 input_index < INPUT_SIZE;
                 input_index = input_index + 1) begin

                read_count = $fscanf(file_handle, "%d", value);

                if (read_count != 1)
                    $fatal(1, "Missing input in sample %0d", sample_index);

                write_input(input_index, value);
            end

            // Read all 64 expected Python outputs.
            for (output_index = 0;
                 output_index < OUTPUT_SIZE;
                 output_index = output_index + 1) begin

                read_count = $fscanf(
                    file_handle, "%d",
                    expected_outputs[output_index]
                );

                if (read_count != 1)
                    $fatal(1, "Missing expected output");
            end

            read_count = $fscanf(
                file_handle, "%d", expected_acc_flag
            );

            if (read_count != 1)
                $fatal(1, "Missing accumulator flag");

            read_count = $fscanf(
                file_handle, "%d", expected_output_flag
            );

            if (read_count != 1)
                $fatal(1, "Missing output saturation flag");

            // Start the layer.
            @(negedge clk);
            start = 1;

            @(posedge clk);
            #1;
            start = 0;

            if (busy !== 1)
                $fatal(1, "Layer did not start");

            // Wait for completion.
            timeout_count = 0;

            while (done !== 1'b1 && timeout_count < 100000) begin
                @(posedge clk);
                #1;
                timeout_count = timeout_count + 1;
            end

            if (done !== 1'b1)
                $fatal(1, "Timeout on sample %0d", sample_index);

            if (busy !== 0)
                $fatal(1, "Layer still busy after completion");

            // Compare aggregate saturation flags.
            if (accumulator_saturated !==
                (expected_acc_flag != 0))
                $fatal(1,
                    "Accumulator flag mismatch in sample %0d",
                    sample_index);

            if (output_saturated !==
                (expected_output_flag != 0))
                $fatal(1,
                    "Output flag mismatch in sample %0d",
                    sample_index);

            // Compare every neuron output.
            for (output_index = 0;
                 output_index < OUTPUT_SIZE;
                 output_index = output_index + 1) begin

                @(negedge clk);
                output_read_address = output_index;

                @(posedge clk);
                #1;

                if ($signed(output_read_value) !==
                    expected_outputs[output_index])
                    $fatal(1,
                        "Sample %0d neuron %0d: expected %0d, got %0d",
                        sample_index,
                        output_index,
                        expected_outputs[output_index],
                        $signed(output_read_value));
            end

            $display(
                "PASS: Sample %0d/%0d, all %0d outputs matched",
                sample_index + 1,
                sample_count,
                OUTPUT_SIZE
            );
        end

        $fclose(file_handle);

        $display("PASS: All trained second-layer outputs matched Python");
        $display("PASS: All accumulator and output saturation flags matched");

        $finish;
    end

endmodule
