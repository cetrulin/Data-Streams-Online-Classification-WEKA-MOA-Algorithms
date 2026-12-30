/*
 *    LegacyAlgorithmsTest.java
 *
 *    @author Andres L. Suarez-Cetrulo (andres dot suarez-cetrulo at ucd dot ie)
 *
 *    Licensed under the Apache License, Version 2.0 (the "License");
 *    you may not use this file except in compliance with the License.
 *    You may obtain a copy of the License at
 *
 *      http://www.apache.org/licenses/LICENSE-2.0
 *
 *    Unless required by applicable law or agreed to in writing, software
 *    distributed under the License is distributed on an "AS IS" BASIS,
 *    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 *    See the License for the specific language governing permissions and
 *    limitations under the License.
 */
import java.io.ByteArrayOutputStream;
import java.io.PrintStream;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashSet;
import java.util.Set;
import moa.classifiers.igngsvm.IGNGSVM;
import moa.classifiers.igngsvm.gng.GNG;
import moa.classifiers.igngsvm.gng.GUnit;
import moa.classifiers.ilvq.Prototipo;
import moa.classifiers.oisvm.OISVM;
import moa.streams.generators.AgrawalGenerator;
import moa.streams.generators.RandomRBFGenerator;
import moa.streams.generators.SEAGenerator;
import weka.core.Attribute;
import weka.core.DenseInstance;
import weka.core.Instance;
import weka.core.Instances;
import weka.filters.Filter;
import weka.filters.supervised.instance.WilsonEditing;

/**
 * Self-contained regression test suite for legacy MOA 2012 / Weka algorithms
 * ({@link GNG}, {@link WilsonEditing}, {@link IGNGSVM}, and {@link OISVM}).
 * Run with {@code java -ea LegacyAlgorithmsTest}.
 */
public class LegacyAlgorithmsTest {

    public static void main(String[] args) throws Exception {
        SEAGenerator gen = new SEAGenerator();
        gen.instanceRandomSeedOption.setValue(42);
        gen.prepareForUse();
        Instance[] data = new Instance[450];
        for (int i = 0; i < data.length; i++) {
            data[i] = (Instance) gen.nextInstance().copy();
        }

        // 1. GNG cycle-free serialization (.copy()) and duplicate-input termination
        GNG gng = new GNG();
        gng.lambdaOption.setValue(10);
        gng.prepareForUse();
        gng.resetLearning();
        for (int i = 0; i < 60; i++) {
            gng.trainOnInstanceImpl(data[i]);
        }
        GNG gngCopy = (GNG) gng.copy();
        assert gngCopy.getS().size() == gng.getS().size() && gng.getS().size() >= 5
                : "GNG cycle-free serialization failed";
        assert gng.BepsilonOption.getCLIChar() == 'e'
                && gng.NepsilonOption.getCLIChar() == 'n'
                && gng.stoppingCriteriaOption.getValue() == 100
                : "Standalone GNG CLI options drifted from master";
        GUnit uA = new GUnit(new double[] {0.0, 0.0}, 0);
        GUnit uB = new GUnit(new double[] {1.0, 1.0}, 0);
        uA.addNeighbor(uB);
        uA.neighbors.get(0).age = 5;
        assert uA.purgeGEdgesAndCheck(5) && uA.neighbors.isEmpty() : "Expected age >= maxAge edge pruning";

        // 2. WilsonEditing Mode 1 preserves subpopulation flag and filters only subpopulation
        ArrayList<Attribute> attrs = new ArrayList<Attribute>();
        attrs.add(new Attribute("x1"));
        attrs.add(new Attribute("x2"));
        attrs.add(new Attribute("cls", Arrays.asList("0", "1")));
        Instances ref = new Instances("ref", attrs, 0);
        ref.setClassIndex(2);
        for (int i = 0; i < 6; i++) {
            double c = i < 3 ? 0.0 : 1.0;
            double base = i < 3 ? 0.0 : 5.0;
            DenseInstance di = new DenseInstance(1.0, new double[] {base + 0.1 * i, base, c});
            di.setDataset(ref);
            ref.add(di);
        }
        Instances sub = new Instances("sub", attrs, 0);
        sub.setClassIndex(2);
        DenseInstance goodSv = new DenseInstance(1.0, new double[] {0.05, 0.0, 0.0});
        goodSv.setDataset(sub);
        sub.add(goodSv);
        DenseInstance badSv = new DenseInstance(1.0, new double[] {0.05, 0.0, 1.0});
        badSv.setDataset(sub);
        sub.add(badSv);

        WilsonEditing we = new WilsonEditing();
        we.setNearestNeighbors(3);
        we.setWilsonMode(1);
        we.setWilsonSubPopulation(sub);
        assert we.getWilsonMode() == 1 : "setWilsonSubPopulation unexpectedly reset wilsonMode";
        we.setInputFormat(ref);
        Instances edited = Filter.useFilter(ref, we);
        assert edited.numInstances() == 7 : "Expected 6 ref + 1 surviving SV, got " + edited.numInstances();

        // 3. IGNGSVM (LibSVM + SMOTE + Wilson Mode 0 & Mode 1) with 0 default stdout spam
        PrintStream origOut = System.out;
        ByteArrayOutputStream captured = new ByteArrayOutputStream();
        System.setOut(new PrintStream(captured));
        try {
            for (int wilsonMode : new int[] {0, 1}) {
                IGNGSVM igng = new IGNGSVM();
                igng.blocksSizeOption.setValue(150);
                igng.lambdaOption.setValue(15);
                igng.wilsonModeOption.setValue(wilsonMode);
                igng.prepareForUse();
                igng.resetLearning();
                int correct = 0;
                for (int i = 0; i < data.length; i++) {
                    double[] v = igng.getVotesForInstance(data[i]);
                    int pred = (v[1] > v[0]) ? 1 : 0;
                    if (i >= 300 && pred == (int) data[i].classValue()) {
                        correct++;
                    }
                    igng.trainOnInstance(data[i]);
                }
                assert !igng.SV.isEmpty() : "Expected retained LibSVM Support Vectors in IGNGSVM";
                assert (100.0 * correct / 150.0) > 70.0 : "Unexpected low IGNGSVM accuracy";
            }

            // 3b. IGNGSVM blocksMode = 1 (-T 1) boundary instance retention
            IGNGSVM boundaryIgng = new IGNGSVM();
            boundaryIgng.blocksModeOption.setValue(1);
            boundaryIgng.lambdaOption.setValue(5);
            boundaryIgng.stoppingModeOption.setValue(25.0);
            boundaryIgng.prepareForUse();
            boundaryIgng.resetLearning();
            for (int i = 0; i < 16; i++) {
                Instance seg0 = (Instance) data[i].copy();
                seg0.setValue(0, 0.0);
                boundaryIgng.trainOnInstance(seg0);
            }
            Instance cross = (Instance) data[16].copy();
            cross.setValue(0, 1.0);
            boundaryIgng.trainOnInstance(cross);
            assert !boundaryIgng.SV.isEmpty() : "Expected boundary-triggered IGNGSVM block training";
            assert boundaryIgng.getVotesForInstance(data[0]).length == 2;

            // 4. OISVM (ILVQ + LibSVM) including sparse zero-feature instance stability
            OISVM oisvm = new OISVM();
            oisvm.tsOption.setValue(150);
            oisvm.prepareForUse();
            oisvm.resetLearning();
            int correctOisvm = 0;
            for (int i = 0; i < data.length; i++) {
                Instance sample = (Instance) data[i].copy();
                if (i % 5 == 0) {
                    sample.setValue(0, 0.0);
                }
                double[] v = oisvm.getVotesForInstance(sample);
                int pred = (v[1] > v[0]) ? 1 : 0;
                if (i >= 300 && pred == (int) sample.classValue()) {
                    correctOisvm++;
                }
                oisvm.trainOnInstance(sample);
            }
            assert !oisvm.SV.isEmpty() : "Expected retained LibSVM Support Vectors in OISVM";
            assert oisvm.SV.get(0).w.length == 3 : "Expected full 3D dense SV vector even with zero features";
            assert (100.0 * correctOisvm / 150.0) > 70.0 : "Unexpected low OISVM accuracy";
            OISVM oisvmCopy = (OISVM) oisvm.copy();
            assert oisvmCopy.SV.size() == oisvm.SV.size() : "OISVM.copy() failed to preserve Prototipo SVs";
            assert Arrays.equals(oisvm.getVotesForInstance(data[0]), oisvmCopy.getVotesForInstance(data[0]))
                    : "OISVM.copy() vote mismatch";

            // 5. OISVM nominal-attribute clamping on AgrawalGenerator + NaN/Infinity guard in IGNGSVM & OISVM
            Instance nanInst = (Instance) data[0].copy();
            nanInst.setValue(0, Double.NaN);
            Instance infInst = (Instance) data[0].copy();
            infInst.setValue(1, Double.POSITIVE_INFINITY);
            IGNGSVM nonFiniteIgng = new IGNGSVM();
            nonFiniteIgng.prepareForUse();
            nonFiniteIgng.resetLearning();
            nonFiniteIgng.trainOnInstance(nanInst);
            nonFiniteIgng.trainOnInstance(infInst);
            assert nonFiniteIgng.trainingWeightSeenByModel() == 0.0 || nonFiniteIgng.SV.isEmpty();

            OISVM nonFiniteOisvm = new OISVM();
            nonFiniteOisvm.prepareForUse();
            nonFiniteOisvm.resetLearning();
            nonFiniteOisvm.trainOnInstance(nanInst);
            nonFiniteOisvm.trainOnInstance(infInst);
            assert nonFiniteOisvm.SV.isEmpty() : "Non-finite rows must not trigger OISVM training";

            AgrawalGenerator ag = new AgrawalGenerator();
            ag.instanceRandomSeedOption.setValue(42);
            ag.prepareForUse();
            OISVM oisvmNominal = new OISVM();
            oisvmNominal.tsOption.setValue(100);
            oisvmNominal.prepareForUse();
            oisvmNominal.resetLearning();
            for (int i = 0; i < 200; i++) {
                Instance agInst = (Instance) ag.nextInstance().copy();
                oisvmNominal.getVotesForInstance(agInst);
                oisvmNominal.trainOnInstance(agInst);
            }
            assert !oisvmNominal.SV.isEmpty() : "Expected OISVM to build LibSVM cleanly on nominal Agrawal attributes";
            for (Prototipo sv : oisvmNominal.SV) {
                assert sv.w.length == 9 : "Expected 9 unbinarized Agrawal features";
                // elevel (slot 3) has 5 values [0..4], car (slot 4) has 20 [0..19], zipcode (slot 5) has 9 [0..8]
                assert sv.w[3] >= 0.0 && sv.w[3] <= 4.0 : "Corrupted nominal elevel in SV: " + sv.w[3];
                assert sv.w[4] >= 0.0 && sv.w[4] <= 19.0 : "Corrupted nominal car in SV: " + sv.w[4];
                assert sv.w[5] >= 0.0 && sv.w[5] <= 8.0 : "Corrupted nominal zipcode in SV: " + sv.w[5];
                assert sv.w[6] > 1000.0 : "Expected unbinarized hvalue > 1000 in slot 6, got " + sv.w[6];
            }

            RandomRBFGenerator rbf3 = new RandomRBFGenerator();
            rbf3.numClassesOption.setValue(3);
            rbf3.modelRandomSeedOption.setValue(7);
            rbf3.instanceRandomSeedOption.setValue(7);
            rbf3.prepareForUse();

            IGNGSVM smoMc = new IGNGSVM();
            smoMc.blocksSizeOption.setValue(90);
            smoMc.lambdaOption.setValue(5);
            smoMc.baseLearnerOption.setValueViaCLIString(
                    "weka.classifiers.functions.SMO -C 1.0 -K weka.classifiers.functions.supportVector.RBFKernel");
            smoMc.prepareForUse();
            smoMc.resetLearning();

            OISVM oisvmSmo = new OISVM();
            oisvmSmo.tsOption.setValue(90);
            oisvmSmo.baseLearnerOption.setValueViaCLIString(
                    "weka.classifiers.functions.SMO -C 1.0 -K weka.classifiers.functions.supportVector.RBFKernel");
            oisvmSmo.prepareForUse();
            oisvmSmo.resetLearning();

            for (int i = 0; i < 180; i++) {
                Instance rInst = (Instance) rbf3.nextInstance().copy();
                smoMc.trainOnInstance(rInst);
                oisvmSmo.trainOnInstance(rInst);
            }
            Set<Integer> igngClasses = new HashSet<Integer>();
            for (GUnit u : smoMc.SV) {
                igngClasses.add(u.getLabel());
            }
            assert igngClasses.size() == 3 : "Expected SMO SVs across all 3 classes in IGNGSVM, got " + igngClasses;
            assert !oisvmSmo.SV.isEmpty() : "Expected SMO SVs extracted in OISVM";

            ArrayList<Attribute> cfAttrs = new ArrayList<Attribute>();
            cfAttrs.add(new Attribute("label", Arrays.asList("0", "1")));
            cfAttrs.add(new Attribute("f1"));
            cfAttrs.add(new Attribute("f2"));
            Instances cfHeader = new Instances("cf", cfAttrs, 0);
            cfHeader.setClassIndex(0);
            OISVM cfOisvm = new OISVM();
            cfOisvm.tsOption.setValue(20);
            cfOisvm.lambdaOption.setValue(4);
            cfOisvm.prepareForUse();
            cfOisvm.resetLearning();
            for (int i = 0; i < 20; i++) {
                int cls = i % 2;
                double base = cls == 0 ? -10.0 : 10.0;
                DenseInstance di = new DenseInstance(1.0, new double[] {cls, base + 0.1 * i, base - 0.1 * i});
                di.setDataset(cfHeader);
                cfOisvm.trainOnInstance(di);
            }
            assert !cfOisvm.SV.isEmpty() && Math.abs(cfOisvm.SV.get(0).w[0]) > 5.0
                    : "Class-first (-c 1) OISVM leaked class index into feature 1";

            smoMc.svInheritanceOption.setValue(2);
            int svBeforeUnaryIgng = smoMc.SV.size();
            for (int i = 0; i < 90; i++) {
                Instance unaryMc = (Instance) rbf3.nextInstance().copy();
                unaryMc.setClassValue(0.0);
                smoMc.trainOnInstance(unaryMc);
            }
            assert smoMc.SV.size() == svBeforeUnaryIgng
                    : "Single-class SMO block without SV inheritance must retain prior SVs";

            for (int i = 0; i < 20; i++) {
                DenseInstance unaryRow = new DenseInstance(1.0, new double[] {0, -10.0 + 0.05 * i, -10.0});
                unaryRow.setDataset(cfHeader);
                cfOisvm.trainOnInstance(unaryRow);
            }
            assert !cfOisvm.SV.isEmpty() : "Unary OISVM block must not wipe SVs";

            IGNGSVM linearSmo = new IGNGSVM();
            linearSmo.blocksSizeOption.setValue(20);
            linearSmo.lambdaOption.setValue(4);
            linearSmo.baseLearnerOption.setValueViaCLIString("weka.classifiers.functions.SMO -C 1.0");
            linearSmo.prepareForUse();
            linearSmo.resetLearning();
            PrintStream origErr = System.err;
            ByteArrayOutputStream errBuf = new ByteArrayOutputStream();
            System.setErr(new PrintStream(errBuf));
            try {
                for (int i = 0; i < 40; i++) {
                    int cls = i % 2;
                    double base = cls == 0 ? -10.0 : 10.0;
                    DenseInstance di = new DenseInstance(1.0, new double[] {cls, base + 0.1 * i, base - 0.1 * i});
                    di.setDataset(cfHeader);
                    linearSmo.trainOnInstance(di);
                }
            } finally {
                System.setErr(origErr);
            }
            String errStr = errBuf.toString("UTF-8");
            assert errStr.contains("linear PolyKernel")
                    && errStr.indexOf("linear PolyKernel") == errStr.lastIndexOf("linear PolyKernel")
                    : "Expected single linear PolyKernel warning on System.err, got: " + errStr;
        } finally {
            System.setOut(origOut);
        }
        String outStr = captured.toString("UTF-8");
        assert !outStr.contains("IGNGSVM") && !outStr.contains("OISVM") && !outStr.contains("Wilson")
                : "Unexpected default stdout spam from algorithms: " + outStr;

        System.out.println("All legacy WEKA-MOA tests passed.");
    }
}
