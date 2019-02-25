for((i=0;i<20;i++));
do
    fn=epoch$i.stdout
    grep "train loss" $fn | cut -d'=' -f2 | head -n 1
done
