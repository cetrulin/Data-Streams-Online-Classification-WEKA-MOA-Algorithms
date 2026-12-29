/*
 *    OISVM.java
 *
 *    @author Andres L. Suarez-Cetrulo (suarezcetrulo at gmail dot com)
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
package moa.classifiers.oisvm;

import java.lang.reflect.Field;
import java.util.ArrayList;
import moa.classifiers.AbstractClassifier;
import moa.classifiers.ilvq.Ilvq;
import moa.classifiers.ilvq.Prototipo;
import moa.core.Measurement;
import moa.options.FloatOption;
import moa.options.IntOption;
import moa.options.WEKAClassOption;
import weka.classifiers.Classifier;
import weka.classifiers.UpdateableClassifier;
import weka.core.DenseInstance;
import weka.core.Instance;
import weka.core.Instances;

/**
 * Online Incremental Support Vector Machine (OI-SVM) for legacy MOA 2012 / Weka streams.
 *
 * <p>Reduces incoming blocks via Incremental Learning Vector Quantization
 * ({@link Ilvq}), merges the resulting prototypes {@code G} with retained
 * Support Vectors {@code SV} from the previous block, and retrains a Weka SVM
 * ({@code LibSVM} by default).</p>
 *
 * <p>References:</p>
 * <ul>
 *   <li>Jun Zheng, Hui Yu, Furao Shen, Jinxi Zhao. An Online Incremental
 *       Learning Support Vector Machine for Large-Scale Data. ICANN 2010,
 *       LNCS 6353, pp. 76-81.</li>
 *   <li>Chih-Chung Chang, Chih-Jen Lin. LIBSVM: A Library for Support Vector
 *       Machines. ACM TIST, 2(3):27, 2011.</li>
 * </ul>
 *
 * @author Andres L. Suarez-Cetrulo
 */
public class OISVM extends AbstractClassifier {

    private static final long serialVersionUID = 1L;

    public FloatOption lambdaOption = new FloatOption("lambda", 'l', "ILVQ insertion interval lambda.", 16);
    public IntOption maxAgeOption = new IntOption("maxAge", 'a', "ILVQ maximum edge age.", 16);
    public IntOption tsOption = new IntOption("blocksSize", 't', "Training block size.", 300);

    public WEKAClassOption baseLearnerOption = new WEKAClassOption(
            "baseLearner",
            'b',
            "Weka SVM classifier to train.",
            Classifier.class,
            "weka.classifiers.functions.LibSVM");

    public Classifier svm;
    private ArrayList<Prototipo> G;
    public ArrayList<Prototipo> SV;

    public double sumOfReductionRatios = 0.0;
    public double meanReductionRatio = 0.0;
    public int blockIteration = 1;

    protected int numberInstances;
    protected Instances TS;
    protected Instances instancesBuffer;
    protected boolean isClassificationEnabled;
    protected boolean isBufferStoring;
    protected boolean m_debug = false;

    @Override
    public boolean isRandomizable() {
        return false;
    }

    @Override
    public void resetLearningImpl() {
        this.SV = new ArrayList<Prototipo>();
        this.G = new ArrayList<Prototipo>();
        this.sumOfReductionRatios = 0.0;
        this.meanReductionRatio = 0.0;
        this.blockIteration = 1;

        try {
            String[] options = weka.core.Utils.splitOptions(this.baseLearnerOption.getValueAsCLIString());
            createWekaClassifier(options);
        } catch (Exception e) {
            System.err.println("Failed to initialize Weka classifier: " + e.getMessage());
        }

        this.numberInstances = 0;
        this.isClassificationEnabled = false;
        this.isBufferStoring = true;
    }

    @Override
    public void trainOnInstanceImpl(Instance inst) {
        if (inst == null || inst.classIsMissing() || !hasFiniteFeatures(inst)) {
            return;
        }

        try {
            if (this.numberInstances == 0) {
                this.instancesBuffer = new Instances(inst.dataset(), 0);
                if (this.svm instanceof UpdateableClassifier) {
                    this.svm.buildClassifier(this.instancesBuffer);
                    this.isClassificationEnabled = true;
                } else {
                    this.isBufferStoring = true;
                }
            }
            this.numberInstances++;

            if (this.svm instanceof UpdateableClassifier) {
                ((UpdateableClassifier) this.svm).updateClassifier(inst);
                return;
            }

            if (this.isBufferStoring) {
                this.instancesBuffer.add((Instance) inst.copy());
            }

            if (this.instancesBuffer.numInstances() >= this.tsOption.getValue()) {
                Instances header = new Instances(inst.dataset(), 0);
                this.TS = new Instances(this.instancesBuffer);
                this.isBufferStoring = false;
                try {
                    this.G.clear();

                    Ilvq ilvq = new Ilvq();
                    ilvq.resetLearningImpl();
                    ilvq.lambdaOption = this.lambdaOption;
                    ilvq.maxAgeOption = this.maxAgeOption;

                    for (int i = 0; i < this.TS.numInstances(); i++) {
                        ilvq.trainOnInstanceImpl(this.TS.get(i));
                    }
                    this.G = ilvq.getG();

                    double blockRatio = (double) this.G.size() / (double) this.tsOption.getValue();
                    this.sumOfReductionRatios += blockRatio;
                    this.meanReductionRatio = this.sumOfReductionRatios / this.blockIteration;
                    this.blockIteration++;

                    Instances combined = new Instances(header, this.G.size() + this.SV.size());
                    for (int i = 0; i < this.G.size(); i++) {
                        Prototipo proto = this.G.get(i);
                        combined.add(buildInstanceFromWeights(header, proto.w, proto.getClase()));
                    }
                    for (int i = 0; i < this.SV.size(); i++) {
                        Prototipo svProto = this.SV.get(i);
                        combined.add(buildInstanceFromWeights(header, svProto.w, svProto.getClase()));
                    }

                    if (combined.numInstances() == 0) {
                        combined = new Instances(this.TS);
                    }

                    buildClassifier(combined);
                    this.isClassificationEnabled = true;

                    updateSupportVectors(header);

                    if (this.m_debug) {
                        System.out.println("OISVM block trained at instance " + this.numberInstances
                                + " (|G|=" + this.G.size()
                                + ", |SV|=" + this.SV.size()
                                + ", meanReduction=" + this.meanReductionRatio + ")");
                    }
                } finally {
                    this.instancesBuffer = new Instances(header, 0);
                    this.isBufferStoring = true;
                }
            }
        } catch (Exception e) {
            if (this.m_debug) {
                e.printStackTrace();
            } else {
                System.err.println("OISVM training error: " + e.getMessage());
            }
        }
    }

    private boolean hasFiniteFeatures(Instance inst) {
        int classIdx = inst.classIndex();
        for (int i = 0; i < inst.numAttributes(); i++) {
            if (i == classIdx) {
                continue;
            }
            if (!Double.isFinite(inst.value(i))) {
                return false;
            }
        }
        return true;
    }

    /**
     * Builds a dense Weka instance matching {@link Ilvq}'s leading-attribute feature layout.
     */
    private Instance buildInstanceFromWeights(Instances header, double[] weights, int classLabel) {
        int numAttrs = header.numAttributes();
        int classIdx = header.classIndex();
        double[] vals = new double[numAttrs];
        int wPos = 0;
        for (int a = 0; a < numAttrs; a++) {
            if (a == classIdx) {
                continue;
            }
            double rawVal = (wPos < weights.length) ? weights[wPos++] : 0.0;
            if (header.attribute(a).isNominal()) {
                int maxIdx = Math.max(0, header.attribute(a).numValues() - 1);
                rawVal = Math.max(0, Math.min(maxIdx, (int) Math.round(rawVal)));
            }
            vals[a] = rawVal;
        }
        if (classIdx >= 0 && classIdx < numAttrs) {
            vals[classIdx] = classLabel;
        }
        DenseInstance out = new DenseInstance(1.0, vals);
        out.setDataset(header);
        return out;
    }

    /**
     * Reconstructs dense Support Vectors from LibSVM's 1-based sparse {@code svm_node[][]} array.
     */
    private void updateSupportVectors(Instances header) {
        this.SV.clear();
        if (this.svm == null) {
            return;
        }
        try {
            Field modelField = findField(this.svm.getClass(), "m_Model");
            if (modelField == null) {
                return;
            }
            modelField.setAccessible(true);
            Object libSvmModel = modelField.get(this.svm);
            if (libSvmModel == null) {
                return;
            }

            int[] label = (int[]) getField(libSvmModel, "label");
            int[] nSV = (int[]) getField(libSvmModel, "nSV");
            Object[][] svNodes = (Object[][]) getField(libSvmModel, "SV");
            if (label == null || nSV == null || svNodes == null) {
                return;
            }

            int numAttrs = header.numAttributes();
            int classIdx = header.classIndex();
            int featLen = classIdx >= 0 ? (numAttrs - 1) : numAttrs;

            for (int i = 0; i < svNodes.length; i++) {
                double[] dense = new double[featLen];
                for (int j = 0; j < svNodes[i].length; j++) {
                    Object node = svNodes[i][j];
                    int oneBasedAttr = ((Number) getField(node, "index")).intValue();
                    double val = ((Number) getField(node, "value")).doubleValue();
                    int attrIdx = oneBasedAttr - 1;
                    if (attrIdx < 0 || attrIdx >= numAttrs || attrIdx == classIdx) {
                        continue;
                    }
                    int slot = (classIdx >= 0 && attrIdx > classIdx) ? (attrIdx - 1) : attrIdx;
                    if (slot >= 0 && slot < featLen) {
                        dense[slot] = val;
                    }
                }

                int svClass = 0;
                int previous = 0;
                for (int c = 0; c < nSV.length; c++) {
                    if (i < previous + nSV[c]) {
                        svClass = label[c];
                        break;
                    }
                    previous += nSV[c];
                }
                this.SV.add(new Prototipo(dense, svClass));
            }
        } catch (Exception e) {
            if (this.m_debug) {
                e.printStackTrace();
            }
        }
    }

    private Field findField(Class<?> cls, String name) {
        Class<?> curr = cls;
        while (curr != null) {
            try {
                return curr.getDeclaredField(name);
            } catch (NoSuchFieldException e) {
                curr = curr.getSuperclass();
            }
        }
        return null;
    }

    @Override
    public double[] getVotesForInstance(Instance inst) {
        double[] votes = new double[inst.numClasses()];
        if (!this.isClassificationEnabled || this.svm == null) {
            for (int i = 0; i < votes.length; i++) {
                votes[i] = 1.0 / votes.length;
            }
        } else {
            try {
                votes = this.svm.distributionForInstance(inst);
            } catch (Exception e) {
                for (int i = 0; i < votes.length; i++) {
                    votes[i] = 1.0 / votes.length;
                }
            }
        }
        return votes;
    }

    public void buildClassifier(Instances trainingData) throws Exception {
        if (!(this.svm instanceof UpdateableClassifier)) {
            String[] options = weka.core.Utils.splitOptions(this.baseLearnerOption.getValueAsCLIString());
            createWekaClassifier(options);
            this.svm.buildClassifier(trainingData);
            this.isBufferStoring = false;
        }
    }

    public void createWekaClassifier(String[] options) throws Exception {
        String classifierName = options[0];
        String[] newoptions = options.clone();
        newoptions[0] = "";
        this.svm = weka.classifiers.AbstractClassifier.forName(classifierName, newoptions);
    }

    protected Object getField(Object o, String name) {
        if (o == null) {
            return null;
        }
        try {
            Field f = findField(o.getClass(), name);
            if (f == null) {
                return null;
            }
            f.setAccessible(true);
            return f.get(o);
        } catch (Exception e) {
            return null;
        }
    }

    @Override
    public void getModelDescription(StringBuilder out, int indent) {
        out.append("Online Incremental SVM by Andres L. Suarez-Cetrulo");
        if (this.svm != null) {
            out.append(". ").append(this.svm.toString());
        }
    }

    @Override
    protected Measurement[] getModelMeasurementsImpl() {
        return new Measurement[] {
            new Measurement("retained support vectors", this.SV != null ? this.SV.size() : 0)
        };
    }
}
