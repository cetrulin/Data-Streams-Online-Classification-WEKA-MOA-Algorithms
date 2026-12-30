/*
 *    WilsonEditing.java
 *    Copyright (C) 2014 Andres L. Suarez-Cetrulo
 *    Copyright (C) 2014 Universidad Carlos III de Madrid, Spain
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
package weka.filters.supervised.instance;

import java.util.Enumeration;
import java.util.Vector;
import weka.core.Capabilities;
import weka.core.Capabilities.Capability;
import weka.core.Instance;
import weka.core.Instances;
import weka.core.Option;
import weka.core.OptionHandler;
import weka.core.RevisionUtils;
import weka.core.TechnicalInformation;
import weka.core.TechnicalInformation.Field;
import weka.core.TechnicalInformation.Type;
import weka.core.TechnicalInformationHandler;
import weka.core.Utils;
import weka.core.neighboursearch.LinearNNSearch;
import weka.core.neighboursearch.NearestNeighbourSearch;
import weka.filters.Filter;
import weka.filters.SupervisedFilter;

/**
 <!-- globalinfo-start -->
 * <p>Prunes noisy instances using Wilson's Edited Nearest-Neighbor (ENN) rule. For more information, see:</p>
 * <p>Dennis L. Wilson (1972). Asymptotic Properties of Nearest Neighbor Rules Using Edited Data.
 * IEEE Transactions on Systems, Man, and Cybernetics, SMC-2(3):408-421.</p>
 <!-- globalinfo-end -->
 *
 <!-- technical-bibtex-start -->
 * <p>BibTeX:</p>
 * <pre>
 * &#64;article{Wilson.1972,
 *    author  = {Dennis L. Wilson},
 *    title   = {Asymptotic Properties of Nearest Neighbor Rules Using Edited Data},
 *    journal = {IEEE Transactions on Systems, Man, and Cybernetics},
 *    volume  = {SMC-2},
 *    number  = {3},
 *    pages   = {408-421},
 *    year    = {1972}
 * }
 * </pre>
 <!-- technical-bibtex-end -->
 *
 <!-- options-start -->
 * <p>Valid options are:</p>
 *
 * <pre> -M &lt;kNN&gt;
 *  Number of nearest neighbors to query (default 3).</pre>
 *
 * <pre> -J &lt;wilsonMode&gt;
 *  Editing scope: 0 edits the entire input population; 1 edits only the
 *  external subpopulation against the input population (default 0).</pre>
 <!-- options-end -->
 *
 * @author Andres L. Suarez-Cetrulo (andres dot suarez-cetrulo at ucd dot ie)
 * @version $Revision: 2 $
 */
public class WilsonEditing extends Filter
        implements SupervisedFilter, OptionHandler, TechnicalInformationHandler {

    private static final long serialVersionUID = 1L;

    protected boolean m_debug = false;

    protected int m_NearestNeighbors = 3;

    protected boolean m_subPopulationMode = false;

    protected Instances m_subpopulation = null;

    public String globalInfo() {
        return "Prunes noisy instances using Wilson's Edited Nearest-Neighbor rule.\n\n"
                + getTechnicalInformation().toString();
    }

    @Override
    public TechnicalInformation getTechnicalInformation() {
        TechnicalInformation result = new TechnicalInformation(Type.ARTICLE);
        result.setValue(Field.AUTHOR, "Dennis L. Wilson");
        result.setValue(Field.TITLE, "Asymptotic Properties of Nearest Neighbor Rules Using Edited Data");
        result.setValue(Field.JOURNAL, "IEEE Transactions on Systems, Man, and Cybernetics");
        result.setValue(Field.YEAR, "1972");
        result.setValue(Field.VOLUME, "SMC-2");
        result.setValue(Field.NUMBER, "3");
        result.setValue(Field.PAGES, "408-421");
        return result;
    }

    @Override
    public String getRevision() {
        return RevisionUtils.extract("$Revision: 2 $");
    }

    @Override
    public Capabilities getCapabilities() {
        Capabilities result = super.getCapabilities();
        result.disableAll();
        result.enableAllAttributes();
        result.enable(Capability.MISSING_VALUES);
        result.enable(Capability.NOMINAL_CLASS);
        return result;
    }

    @Override
    public Enumeration<Option> listOptions() {
        Vector<Option> options = new Vector<Option>();
        options.addElement(new Option(
                "\tSpecifies the number of nearest neighbors to use\n\t(default 3).",
                "M",
                1,
                "-M <kNN>"));
        options.addElement(new Option(
                "\tSpecifies the Wilson Editing mode (0 = entire population, 1 = subpopulation)\n\t(default 0).",
                "J",
                1,
                "-J <wilsonMode>"));
        return options.elements();
    }

    @Override
    public void setOptions(String[] options) throws Exception {
        String knnStr = Utils.getOption('M', options);
        if (knnStr.length() != 0) {
            setNearestNeighbors(Integer.parseInt(knnStr));
        } else {
            setNearestNeighbors(3);
        }

        String modeStr = Utils.getOption('J', options);
        if (modeStr.length() != 0) {
            setWilsonMode(Integer.parseInt(modeStr));
        } else {
            setWilsonMode(0);
        }
    }

    @Override
    public String[] getOptions() {
        Vector<String> result = new Vector<String>();
        result.add("-M");
        result.add(String.valueOf(getNearestNeighbors()));
        result.add("-J");
        result.add(String.valueOf(getWilsonMode()));
        return result.toArray(new String[result.size()]);
    }

    /**
     * Sets the external subpopulation (e.g. inherited Support Vectors) filtered when {@code wilsonMode == 1}.
     *
     * @param inst subpopulation instances to filter against the main input dataset
     */
    public void setWilsonSubPopulation(Instances inst) {
        this.m_subpopulation = inst;
        if (!this.m_subPopulationMode && this.m_debug) {
            System.err.println("Note: subpopulation assigned while wilsonMode == 0.");
        }
    }

    public Instances getWilsonSubPopulation(Instances unused) {
        return getSubPopulation();
    }

    public Instances getSubPopulation() {
        return this.m_subPopulationMode ? this.m_subpopulation : null;
    }

    public void setWilsonMode(int value) {
        if (value == 0) {
            this.m_subPopulationMode = false;
        } else if (value == 1) {
            this.m_subPopulationMode = true;
        } else {
            throw new IllegalArgumentException("Wilson Editing mode must be 0 or 1, got: " + value);
        }
    }

    public int getWilsonMode() {
        return this.m_subPopulationMode ? 1 : 0;
    }

    public String nearestNeighborsTipText() {
        return "The number of nearest neighbors to query.";
    }

    public void setNearestNeighbors(int value) {
        if (value >= 1) {
            this.m_NearestNeighbors = value;
        } else {
            throw new IllegalArgumentException("Nearest neighbors must be >= 1, got: " + value);
        }
    }

    public int getNearestNeighbors() {
        return this.m_NearestNeighbors;
    }

    public void setDebug(boolean debug) {
        this.m_debug = debug;
    }

    public boolean getDebug() {
        return this.m_debug;
    }

    @Override
    public boolean setInputFormat(Instances instanceInfo) throws Exception {
        super.setInputFormat(instanceInfo);
        super.setOutputFormat(instanceInfo);
        return true;
    }

    @Override
    public boolean input(Instance instance) {
        if (getInputFormat() == null) {
            throw new IllegalStateException("No input instance format defined");
        }
        if (this.m_NewBatch) {
            resetQueue();
            this.m_NewBatch = false;
        }
        if (this.m_FirstBatchDone) {
            push(instance);
            return true;
        }
        bufferInput(instance);
        return false;
    }

    @Override
    public boolean batchFinished() throws Exception {
        if (getInputFormat() == null) {
            throw new IllegalStateException("No input instance format defined");
        }
        if (!this.m_FirstBatchDone) {
            doWilson();
        }
        flushInput();
        this.m_NewBatch = true;
        this.m_FirstBatchDone = true;
        return numPendingOutput() != 0;
    }

    public boolean compareNeighbours(Instances neighbours, Instance target) {
        double halfOfKnn = neighbours.numInstances() / 2.0;
        int numMatches = 0;
        for (int j = 0; j < neighbours.numInstances(); j++) {
            if (neighbours.get(j).classValue() == target.classValue()) {
                numMatches++;
                if (numMatches > halfOfKnn) {
                    return true;
                }
            }
        }
        return false;
    }

    protected void printInfo() {
        if (!this.m_debug) {
            return;
        }
        System.out.println("WilsonEditing k=" + getNearestNeighbors()
                + ", mode=" + (getWilsonMode() == 0 ? "full-population" : "subpopulation"));
    }

    protected void doWilson() throws Exception {
        Instances inputData = getInputFormat();
        Instances reduced = new Instances(inputData, 0);
        printInfo();
        NearestNeighbourSearch nnSearch = new LinearNNSearch();

        if (this.m_subPopulationMode) {
            // Subpopulation mode (-J 1): query k-NN over the reference prototype pool while pruning only m_subpopulation.
            if (this.m_subpopulation != null
                    && this.m_subpopulation.numInstances() > 0
                    && inputData.numInstances() > 0) {
                Instances referencePool = new Instances(inputData);
                nnSearch.setInstances(referencePool);
                int kEff = Math.min(getNearestNeighbors(), referencePool.numInstances());
                for (int idx = 0; idx < this.m_subpopulation.numInstances(); idx++) {
                    Instance candidate = this.m_subpopulation.get(idx);
                    if (candidate.classIsMissing()) {
                        continue;
                    }
                    Instances neighbours = nnSearch.kNearestNeighbours(candidate, kEff);
                    if (compareNeighbours(neighbours, candidate)) {
                        reduced.add(candidate);
                    }
                }
                if (this.m_debug) {
                    System.out.println(this.m_subpopulation.numInstances()
                            + " inherited SVs -> " + reduced.numInstances() + " retained");
                }
            }
        } else {
            // Full-population mode (-J 0): leave-one-out k-NN majority check across all input instances.
            if (inputData.numInstances() <= 1) {
                for (int idx = 0; idx < inputData.numInstances(); idx++) {
                    reduced.add(inputData.get(idx));
                }
            } else {
                int kEff = Math.min(getNearestNeighbors(), inputData.numInstances() - 1);
                for (int count = 0; count < inputData.numInstances(); count++) {
                    Instance candidate = inputData.get(count);
                    if (candidate.classIsMissing()) {
                        continue;
                    }
                    // Exclude the candidate itself before querying its k nearest neighbors.
                    Instances tempAux = new Instances(inputData);
                    tempAux.delete(count);
                    nnSearch.setInstances(tempAux);
                    Instances neighbours = nnSearch.kNearestNeighbours(candidate, kEff);
                    if (compareNeighbours(neighbours, candidate)) {
                        reduced.add(candidate);
                    }
                }
            }
            if (this.m_debug) {
                System.out.println(inputData.numInstances()
                        + " prototypes -> " + reduced.numInstances() + " retained");
            }
        }

        // Subpopulation mode outputs the unpruned reference input pool followed by the retained subpopulation.
        if (this.m_subPopulationMode) {
            for (int idx = 0; idx < inputData.numInstances(); idx++) {
                push((Instance) inputData.get(idx).copy());
            }
        }
        for (int idx = 0; idx < reduced.numInstances(); idx++) {
            push((Instance) reduced.get(idx).copy());
        }
    }

    public static void main(String[] args) {
        runFilter(new WilsonEditing(), args);
    }
}
