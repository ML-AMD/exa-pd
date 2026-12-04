import numpy as np
import os
from jobs.lammpsJob import *
from tools.utils import *
import sys


class pem_simulator(lammpsJobGroup):
    """
    Set up LAMMPS jobs for nucleation simulation using the
    persistent-embryo method (PEM).

    Parameters
    ----------
    data_in : str
        Initial structure file containing a crystal embryo in liquid
        in LAMMPS data format.
    Tlist : list of float
        Temperatures to run PEM at.
    Tmelt: float
        A high temperature to melt the crystal to create initial liquid
        structure.
    directory : str
        Path to the group directory where job subfolders are created.
    rcut: float
        Cut-off distance for identifying nearest neighbors.
    repeat:
        Number of independent simulations, each initiated with a different
        random seed.
    Nembryo : int
        Number of atoms in the initial crystal embryo.
    Nsc : int
        Sub-critical size for terminating the spring force.
    order_parameter : dict
        Validated order-parameter configuration provided by pemJobs.
        Alignment uses "score_cut", "template", and "cluster_cut";
        BOO uses "boo_cut" and "minNeigh".
    extra : dict, optional
        Overrides for PEM run parameters; unspecified values use defaults.
    """

    def __init__(self,
                 data_in,
                 Tlist,
                 Tmelt,
                 directory,
                 rcut,
                 Nembryo,
                 Nsc,
                 repeat,
                 order_parameter,
                 extra=None):
        super().__init__(directory)
        self._datain = data_in
        self._Tlist = Tlist
        self._Tmelt = Tmelt
        self._rcut = rcut
        self._Nembryo = Nembryo
        self._Nsc = Nsc
        self._repeat = repeat
        self.order_parameter = order_parameter
        defaults = {
            "update_steps": 3000,
            "dump_steps": 10000,
            "nloop": 10000,
            "kspr0": 100.0,
            "melt_max_blocks": 100,
            "melt_extra_steps": 10000,
            "cool_steps": 1000,
            "equil_steps": 1000,
            "mirror": 0,
        }
        self.extra = defaults.copy()
        self.extra.update(extra or {})
        natom, ntyp, nab = read_lmp_data(self._datain, read_nab=True)
        self._natom = natom
        self._ntyp = ntyp

    def setup(self, general):
        """
        Create job directories and LAMMPS input scripts for all temperatures.

        Parameters
        ----------
        general : lammpsPara
            General LAMMPS parameters (units, pair potential, neighbor settings,
            masses, timestep, thermo frequency, pressure, Tdamp/Pdamp, run length).
        """
        natom = self._natom
        for T in self._Tlist:
            for i in range(self._repeat):
                job_dir = f"{self._dir}/T{T:g}-run{i}"
                job_dir = (
                    f"{self._dir}/T{T:g}-Nembr{self._Nembryo}"
                    f"-Nsc{self._Nsc}-run{i}"
                )
                scriptFile = f"{job_dir}/lmp.in"
                job = lammpsJob(directory=job_dir,
                                scriptFile=scriptFile)
                if not os.path.exists(scriptFile):
                    self.write_script(job._script, general, T)
                self._jobList.append(job)

    def write_script(self, scriptFile, general, T):
        """
        Write a LAMMPS input script for nucleation simulations using the
        Persistent Embryo Method (PEM).

        Parameters
        ----------
        scriptFile : str
            Output path for the LAMMPS input script.
        general : lammpsPara
            General LAMMPS parameters.
        T : float
            Target temperature.
        """
        extra = self.extra
        baro_style = (f"iso {general.pressure} {general.pressure} "
                      f"{general.Pdamp}")
        f = open(scriptFile, 'wt')
        f.write("# Persistent Embryo Method nucleation simulation\n")
        f.write("\n")
        f.write(f"units           {general.units}\n")
        f.write("boundary        p p p\n")
        f.write("atom_style      atomic\n")
        f.write("atom_modify     map array\n")
        f.write("\n")

        f.write(f"read_data       {self._datain}\n")
        f.write("\n")

        f.write(general.pair._cmd)
        if general.neighbor is not None:
            f.write(f"neighbor        {general.neighbor}\n")
            f.write(f"neigh_modify    {general.neigh_modify}\n")
        f.write("\n")

        f.write("# set constant\n")
        f.write("   # MD\n")
        f.write(
            f"   variable        vseed equal {np.random.randint(1000000)}\n")
        f.write(f"   variable        temp equal {T}\n")
        f.write(f"   variable        htemp equal {self._Tmelt}\n")
        f.write(f"   variable        nloop equal {extra['nloop']}\n")
        f.write(f"   variable        rcut equal {self._rcut}\n")
        method = self.order_parameter["method"]
        if method == "alignment":
            score_cut = self.order_parameter["score_cut"]
            cluster_cut = self.order_parameter["cluster_cut"]
            template = self.order_parameter["template"]
            f.write("   # Template alignment parameters\n")
            f.write(f"   variable        score_cut equal {score_cut}\n")
            f.write(f"   variable        cluster_cut equal {cluster_cut}\n")
        elif method == "boo":
            boo_cut = self.order_parameter["boo_cut"]
            minNeigh = self.order_parameter["minNeigh"]
            f.write("   # BOO_Q6 parameters\n")
            f.write(f"   variable        qq6_cut equal {boo_cut}\n")
            f.write(f"   variable        connect_cut equal {minNeigh}\n")
        f.write("   # spring constant k=kspr0*scaler, while scaler=(Nsc-Nsolid)/Nsc\n")
        f.write(f"   variable        kspr0 equal {extra['kspr0']}\n")
        f.write(
            f"   variable        update_steps equal {extra['update_steps']}\n")
        if extra["dump_steps"] > 0:
            f.write(
                f"   variable        dump_steps equal {extra['dump_steps']}\n")
        f.write(f"   variable        Nsc equal {self._Nsc}\n")
        f.write(f"   variable        Nbreak equal {5 * self._Nsc}\n\n")

        f.write("# set embryo (seed) at the center of the box\n")
        f.write(f"group           seed id <= {self._Nembryo}\n")
        f.write(f"group           liquid id > {self._Nembryo}\n")
        f.write("\n")
        f.write("# crystalline order parameter\n")
        if method == "alignment":
            f.write(
                f"compute         pemscore all align/template/atom {template} "
                f"${{cluster_cut}} random_time 100 resize 5 mirror {extra['mirror']}\n")
            f.write("variable        solid_atom atom \"c_pemscore <= v_score_cut\"\n")
            f.write(
                "group           solid dynamic all var solid_atom every ${update_steps}\n")
            dump_op = "c_pemscore"
        elif method == "boo":
            f.write(
                "compute         Q6 all orientorder/atom degrees 1 6 components 6 nnn NULL cutoff ${rcut}\n")
            f.write(
                "compute         QConn all coord/atom orientorder Q6 ${qq6_cut}\n")
            f.write("variable        q6Coor atom \"c_QConn >= v_connect_cut\"\n")
            f.write(
                "group           solid dynamic all var q6Coor every ${update_steps}\n")
            dump_op = "c_QConn"
        f.write("compute         clustering solid cluster/atom ${rcut}\n")
        f.write("compute         cluster_index solid chunk/atom c_clustering\n")
        f.write(
            "compute         cluster_size  solid property/chunk cluster_index count\n")
        f.write("variable        Nsolid equal max(c_cluster_size)\n")

        if general.timestep is not None:
            f.write(f"timestep        {general.timestep}\n")
        f.write("\n")
        f.write("compute         scom seed com\n")
        f.write("variable        scomx equal c_scom[1]\n")
        f.write("variable        scomy equal c_scom[2]\n")
        f.write("variable        scomz equal c_scom[3]\n")
        f.write("\n")
        f.write(f"thermo          {general.thermo}\n")
        f.write(
            "thermo_style    custom step temp etotal pe ke press enthalpy vol v_scomx v_scomy v_scomz\n\n")

        f.write("# generate initial liquid\n")
        f.write(
            "velocity all create ${htemp} ${vseed} rot yes dist gaussian\n")
        f.write(
            f"fix            anneal liquid npt temp ${{htemp}} ${{htemp}} {general.Tdamp} {baro_style}\n")
        f.write(f"variable       nsolid_stop equal {self._Nembryo}\n")
        f.write("label          melt_loop\n")
        f.write(f"   variable       iblock loop {extra['melt_max_blocks']}\n")
        f.write("   run            ${update_steps}\n")
        f.write(
            '   print          "Melt check: step = $(step), Nsolid = ${Nsolid}"\n')
        f.write(
            '   if "${Nsolid} < ${nsolid_stop}" then "jump SELF melt_done"\n')
        f.write("   next           iblock\n")
        f.write("   jump           SELF melt_loop\n")
        f.write('print          "WARNING: Melting criterion not reached"\n')
        f.write("jump           SELF melt_finish\n")
        f.write("label          melt_done\n")
        f.write('print          "Melting criterion satisfied at step $(step)"\n')
        f.write("label          melt_finish\n")
        f.write(
            f"run            {extra['melt_extra_steps']} # additional high-temperature melting safeguard\n")
        f.write(
            'print          "Liquid background successfully melted at step $(step)"\n')
        f.write("unfix          anneal\n")
        f.write(
            f"fix            cool liquid npt temp ${{htemp}} ${{temp}} {general.Tdamp} {baro_style}\n")
        f.write(f"run            {extra['cool_steps']}\n")
        f.write("unfix          cool\n")
        f.write("\n")

        f.write("variable        scaler equal 0.01\n")
        f.write("variable        kspr equal ${kspr0}*${scaler}\n")
        f.write("# equilibrate\n")
        f.write("fix             spring seed spring/self ${kspr} xyz\n")
        f.write("fix_modify      spring energy no\n")
        f.write(
            f"fix             eql all npt temp ${{temp}} ${{temp}} {general.Tdamp} {baro_style}\n")
        f.write("fix             com_seed seed recenter INIT INIT INIT shift all\n")
        f.write(f"run             {extra['equil_steps']}\n")
        f.write("unfix           eql\n")
        f.write("unfix           com_seed\n")
        f.write("unfix           spring\n")
        f.write("\n")

        f.write("# nucleation start\n")
        f.write("reset_timestep  0\n")
        f.write("thermo          1000\n")
        f.write(
            "thermo_style    custom step temp etotal pe ke press enthalpy vol "
            f"v_scomx v_scomy v_scomz v_Nsolid\n")
        f.write("run             0\n")
        f.write("\n")

        f.write("# NPT\n")
        f.write(
            f"fix             ncl all npt temp  ${{temp}} ${{temp}} {general.Tdamp} {baro_style}\n")
        f.write("fix             nodrift all momentum 1 linear 1 1 1\n")
        f.write("fix             com_seed seed recenter INIT INIT INIT shift all\n")
        f.write("\n")

        f.write("#define unwrapped positions relative to COM\n")
        f.write("compute         uwpos all property/atom xu yu zu\n")
        f.write("variable        px  atom c_uwpos[1]-v_scomx\n")
        f.write("variable        py  atom c_uwpos[2]-v_scomy\n")
        f.write("variable        pz  atom c_uwpos[3]-v_scomz\n")
        f.write("\n")

        f.write("# store initial seeds' positions\n")
        f.write("fix             pseed0 seed store/state 0 v_px v_py v_pz\n")
        f.write("\n")

        f.write("variable        scaler equal 0.1\n")
        f.write("\n")

        f.write(
            "thermo_style    custom step temp etotal pe ke press enthalpy vol v_Nsolid  v_kspr\n")
        if extra["dump_steps"] > 0:
            f.write(
                "dump            2 all custom ${dump_steps} all.*.atom "
                f"id type xs ys zs vx vy vz {dump_op}\n")
            f.write("dump_modify     2 sort id\n\n")
        f.write("# pem loop starts\n")
        f.write("label           loop_mark\n")
        f.write("   variable        j loop ${nloop}\n")
        f.write("   variable        kspr equal ${kspr0}*${scaler}\n")
        f.write("   print           \"LOOP= ${j} starts,  k= ${kspr}\"\n")
        f.write("   variable        sprx atom ${kspr}*(f_pseed0[1]-v_px)\n")
        f.write("   variable        spry atom ${kspr}*(f_pseed0[2]-v_py)\n")
        f.write("   variable        sprz atom ${kspr}*(f_pseed0[3]-v_pz)\n")
        f.write(
            "   fix             spring seed addforce v_sprx v_spry v_sprz every 1\n")
        f.write("   run             ${update_steps}\n")
        f.write("\n")
        f.write("   # update spring constant according to Nsolid\n")
        f.write("   variable        ss equal (${Nsc}-${Nsolid})/${Nsc}\n")
        f.write("   variable        scaler equal (${ss}>0)*${ss}\n")
        f.write(
            "   print           \"LOOP= ${j} k= ${kspr} finished. Nsolid= ${Nsolid} Nsc= ${Nsc}\"\n")
        f.write("\n")
        f.write("   if \"${Nsolid} > ${Nbreak}\" then \"jump  SELF break\"\n")
        f.write("   unfix           spring\n")
        f.write("   next            j\n")
        f.write("   jump            SELF loop_mark\n")
        f.write("\n")
        f.write("label           break\n")
        if extra["dump_steps"] > 0:
            f.write("undump          2\n")

        f.close()
